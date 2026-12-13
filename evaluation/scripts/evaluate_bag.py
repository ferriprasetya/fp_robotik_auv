#!/usr/bin/env python3
"""Automated ROS 2 Bag Evaluation Script (PIC: Anggota 8).

Computes all 6 quantitative validation metrics defined in README.md & TRAINING_PLAN.md
from ROS 2 bag recordings (`.db3` or `.mcap`) or JSON telemetry files:

1. Trajectory & Station-Keeping RMSE (m) — overall, per-axis, and per-FSM state
2. Disturbance Rejection (Settling Time [s], Thruster Saturation Rate [%])
   & Control Loop Latency (ms)
3. Defect Detection Accuracy / Recall (%), Precision (%), F1, & False-Positive Rate (%)
4. Obstacle Clearance & Collision Rate (%) (min clearance, stand-off deviation from 1.5 m)
5. Control Effort / Energy Proxy: E_proxy = sum_{t} sum_{i=1..8} tau_{i,t}^2 * dt
6. Sim-to-Sim Transfer Gap (Fossen Python env vs Gazebo Harmonic)

Supports both single-bag evaluation (`--bag`) and multi-trial experiment matrix
aggregation (`--bags-dir`) across scenarios (E1-E4) and controllers (SAC, PPO, PID).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OIL_RIG_GT = REPO_ROOT / "evaluation" / "config" / "oil_rig_defect_ground_truth.json"
DEFAULT_PIER_GT = REPO_ROOT / "ros2_ws" / "src" / "auv_gazebo" / "config" / "defect_ground_truth.json"

WORLD_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "oil_rig": {
        "spawn_offset_xy": (-17.0, -9.0),
        "ground_truth": DEFAULT_OIL_RIG_GT,
        "ideal_standoff_m": 1.5,
    },
    "submerged_pier": {
        "spawn_offset_xy": (0.95, 0.0),
        "ground_truth": DEFAULT_PIER_GT,
        "ideal_standoff_m": 1.5,
    },
}

FSM_STATE_NAMES = {
    0: "TRANSIT",
    1: "INSPECT_SCAN",
    2: "STATION_KEEP",
}


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass
class OdomSample:
    t: float  # seconds
    x: float
    y: float
    z: float
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    frame_id: str = "odom"


@dataclass
class TargetSample:
    t: float
    x: float
    y: float
    z: float
    frame_id: str = "world"


@dataclass
class FsmSample:
    t: float
    state: int
    state_name: str
    waypoint_index: int = 0
    total_waypoints: int = 0


@dataclass
class DefectSample:
    t: float
    defect_type: str
    confidence: float
    x: float
    y: float
    z: float
    standoff_distance: float
    frame_id: str = "world"


@dataclass
class ThrusterSample:
    t: float
    thrusts: List[float]  # 8 channels (N or PWM-scaled thrust)


@dataclass
class RangeSample:
    t: float
    min_range_m: float
    source: str  # "sonar", "lidar", or "scan"


@dataclass
class BagTelemetry:
    odom: List[OdomSample] = field(default_factory=list)
    targets: List[TargetSample] = field(default_factory=list)
    fsm: List[FsmSample] = field(default_factory=list)
    defects: List[DefectSample] = field(default_factory=list)
    thrusters: List[ThrusterSample] = field(default_factory=list)
    ranges: List[RangeSample] = field(default_factory=list)
    cmd_wrench_times: List[float] = field(default_factory=list)
    odom_bag_times: List[float] = field(default_factory=list)
    thruster_bag_times: List[float] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# PointCloud2 & ROS 2 Bag Parsing
# ---------------------------------------------------------------------------


def _extract_pc2_min_range(msg: Any, min_valid: float = 0.05, max_valid: float = 50.0) -> Optional[float]:
    """Compute minimum Euclidean distance from a sensor_msgs/PointCloud2 message."""
    fields = {f.name: f for f in msg.fields}
    if not {"x", "y", "z"}.issubset(fields.keys()):
        return None
    x_off = fields["x"].offset
    y_off = fields["y"].offset
    z_off = fields["z"].offset
    step = int(msg.point_step)
    data = bytes(msg.data)
    if step <= 0 or len(data) < step:
        return None
    endian = ">" if getattr(msg, "is_bigendian", False) else "<"
    n_pts = len(data) // step
    min_d2 = float("inf")
    found = False
    for i in range(n_pts):
        base = i * step
        x = struct.unpack_from(f"{endian}f", data, base + x_off)[0]
        y = struct.unpack_from(f"{endian}f", data, base + y_off)[0]
        z = struct.unpack_from(f"{endian}f", data, base + z_off)[0]
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            continue
        d2 = x * x + y * y + z * z
        if min_valid * min_valid <= d2 <= max_valid * max_valid and d2 < min_d2:
            min_d2 = d2
            found = True
    return math.sqrt(min_d2) if found else None


def _stamp_to_sec(stamp: Any, fallback_ns: int) -> float:
    sec = getattr(stamp, "sec", 0)
    nanosec = getattr(stamp, "nanosec", 0)
    t = float(sec) + float(nanosec) * 1e-9
    return t if t > 0.0 else float(fallback_ns) * 1e-9


def load_telemetry_from_json(json_path: Path) -> BagTelemetry:
    """Load structured telemetry from a JSON file (for tests & offline interchange)."""
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    tel = BagTelemetry(metadata=raw.get("metadata", {}))
    for r in raw.get("odom", []):
        tel.odom.append(OdomSample(**r))
    for r in raw.get("targets", []):
        tel.targets.append(TargetSample(**r))
    for r in raw.get("fsm", []):
        tel.fsm.append(FsmSample(**r))
    for r in raw.get("defects", []):
        tel.defects.append(DefectSample(**r))
    for r in raw.get("thrusters", []):
        tel.thrusters.append(ThrusterSample(**r))
    for r in raw.get("ranges", []):
        tel.ranges.append(RangeSample(**r))
    tel.cmd_wrench_times = [float(x) for x in raw.get("cmd_wrench_times", [])]
    tel.odom_bag_times = [float(x) for x in raw.get("odom_bag_times", [])]
    tel.thruster_bag_times = [float(x) for x in raw.get("thruster_bag_times", [])]
    return tel


def _detect_storage_id(bag_path: Path) -> str:
    meta_yaml = bag_path / "metadata.yaml"
    if meta_yaml.is_file():
        text = meta_yaml.read_text(encoding="utf-8", errors="ignore")
        if "storage_identifier: mcap" in text:
            return "mcap"
        if "storage_identifier: sqlite3" in text:
            return "sqlite3"
    if any(bag_path.glob("*.mcap")) or bag_path.suffix == ".mcap":
        return "mcap"
    return "sqlite3"


def load_telemetry_from_rosbag(bag_path: Path) -> BagTelemetry:
    """Parse a ROS 2 bag directory (`.db3` or `.mcap`) using rosbag2_py."""
    try:
        import rosbag2_py  # type: ignore
        from rclpy.serialization import deserialize_message  # type: ignore
        from rosidl_runtime_py.utilities import get_message  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "rosbag2_py / rclpy not available in current Python environment. "
            "Source your ROS 2 setup.bash (e.g. `source /opt/ros/humble/setup.bash && "
            "source ros2_ws/install/setup.bash`) before reading ROS 2 bags."
        ) from exc

    storage_id = _detect_storage_id(bag_path)
    reader = rosbag2_py.SequentialReader()
    storage_options = rosbag2_py.StorageOptions(uri=str(bag_path), storage_id=storage_id)
    converter_options = rosbag2_py.ConverterOptions(
        input_serialization_format="cdr",
        output_serialization_format="cdr",
    )
    reader.open(storage_options, converter_options)

    topic_types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    msg_classes: Dict[str, Any] = {}
    interested = {
        "/odom/filtered",
        "/target_pose",
        "/fsm/state",
        "/inspect_surface",
        "/thrusters/pwm",
        "/cmd_wrench",
        "/sonar",
        "/lidar/points",
        "/scan",
    }
    for topic in interested:
        if topic in topic_types:
            try:
                msg_classes[topic] = get_message(topic_types[topic])
            except Exception:
                # Custom message may not be sourced; skip gracefully
                pass

    tel = BagTelemetry(metadata={"bag_path": str(bag_path), "storage_id": storage_id, "topics": topic_types})

    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        if topic not in msg_classes:
            continue
        msg = deserialize_message(data, msg_classes[topic])
        t_bag = float(t_ns) * 1e-9

        if topic == "/odom/filtered":
            t_msg = _stamp_to_sec(msg.header.stamp, t_ns)
            pos = msg.pose.pose.position
            lin = msg.twist.twist.linear
            tel.odom.append(
                OdomSample(
                    t=t_msg,
                    x=float(pos.x),
                    y=float(pos.y),
                    z=float(pos.z),
                    vx=float(lin.x),
                    vy=float(lin.y),
                    vz=float(lin.z),
                    frame_id=str(msg.header.frame_id or "odom"),
                )
            )
            tel.odom_bag_times.append(t_bag)

        elif topic == "/target_pose":
            t_msg = _stamp_to_sec(msg.header.stamp, t_ns)
            pos = msg.pose.position
            tel.targets.append(
                TargetSample(
                    t=t_msg,
                    x=float(pos.x),
                    y=float(pos.y),
                    z=float(pos.z),
                    frame_id=str(msg.header.frame_id or "world"),
                )
            )

        elif topic == "/fsm/state":
            t_msg = _stamp_to_sec(msg.header.stamp, t_ns)
            state_int = int(msg.state)
            state_name = str(msg.state_name or FSM_STATE_NAMES.get(state_int, f"STATE_{state_int}"))
            tel.fsm.append(
                FsmSample(
                    t=t_msg,
                    state=state_int,
                    state_name=state_name,
                    waypoint_index=int(getattr(msg, "current_waypoint_index", 0)),
                    total_waypoints=int(getattr(msg, "total_waypoints", 0)),
                )
            )

        elif topic == "/inspect_surface":
            t_msg = _stamp_to_sec(msg.header.stamp, t_ns)
            pos = msg.position
            tel.defects.append(
                DefectSample(
                    t=t_msg,
                    defect_type=str(msg.defect_type).strip().lower(),
                    confidence=float(msg.confidence),
                    x=float(pos.x),
                    y=float(pos.y),
                    z=float(pos.z),
                    standoff_distance=float(msg.standoff_distance),
                    frame_id=str(msg.header.frame_id or "world"),
                )
            )

        elif topic == "/thrusters/pwm":
            tel.thrusters.append(ThrusterSample(t=t_bag, thrusts=[float(v) for v in msg.data]))
            tel.thruster_bag_times.append(t_bag)

        elif topic == "/cmd_wrench":
            tel.cmd_wrench_times.append(t_bag)

        elif topic == "/sonar":
            r_min = _extract_pc2_min_range(msg, min_valid=0.05, max_valid=6.5)
            if r_min is not None:
                tel.ranges.append(RangeSample(t=t_bag, min_range_m=r_min, source="sonar"))

        elif topic == "/lidar/points":
            r_min = _extract_pc2_min_range(msg, min_valid=0.10, max_valid=12.5)
            if r_min is not None:
                tel.ranges.append(RangeSample(t=t_bag, min_range_m=r_min, source="lidar"))

        elif topic == "/scan":
            r_min_valid = max(float(getattr(msg, "range_min", 0.1)), 0.05)
            r_max_valid = min(float(getattr(msg, "range_max", 12.0)), 12.5)
            valid = [float(r) for r in msg.ranges if math.isfinite(r) and r_min_valid <= r <= r_max_valid]
            if valid:
                tel.ranges.append(RangeSample(t=t_bag, min_range_m=min(valid), source="scan"))

    return tel


def load_telemetry(path: Path) -> BagTelemetry:
    if path.is_file() and path.suffix.lower() == ".json":
        return load_telemetry_from_json(path)
    return load_telemetry_from_rosbag(path)


# ---------------------------------------------------------------------------
# Helper Alignment Utilities
# ---------------------------------------------------------------------------


def _to_world_xy(x: float, y: float, frame_id: str, spawn_offset_xy: Tuple[float, float]) -> Tuple[float, float]:
    """Convert odom-frame horizontal coordinates to world frame using spawn offset."""
    if frame_id.strip().lower() == "odom":
        return x + spawn_offset_xy[0], y + spawn_offset_xy[1]
    return x, y


def _aligned_trajectory_arrays(
    tel: BagTelemetry,
    spawn_offset_xy: Tuple[float, float],
) -> Dict[str, np.ndarray]:
    """Align /odom/filtered with latest /target_pose and /fsm/state."""
    if not tel.odom or not tel.targets:
        return {}

    odom_sorted = sorted(tel.odom, key=lambda s: s.t)
    tgt_sorted = sorted(tel.targets, key=lambda s: s.t)
    fsm_sorted = sorted(tel.fsm, key=lambda s: s.t)

    tgt_times = np.array([s.t for s in tgt_sorted], dtype=float)
    fsm_times = np.array([s.t for s in fsm_sorted], dtype=float) if fsm_sorted else np.array([], dtype=float)

    t_arr: List[float] = []
    pos_w: List[Tuple[float, float, float]] = []
    tgt_w: List[Tuple[float, float, float]] = []
    fsm_states: List[str] = []

    for o in odom_sorted:
        idx = int(np.searchsorted(tgt_times, o.t, side="right")) - 1
        if idx < 0:
            idx = 0
        tgt = tgt_sorted[idx]

        ox, oy = _to_world_xy(o.x, o.y, o.frame_id, spawn_offset_xy)
        tx, ty = _to_world_xy(tgt.x, tgt.y, tgt.frame_id, spawn_offset_xy)

        if fsm_sorted:
            f_idx = int(np.searchsorted(fsm_times, o.t, side="right")) - 1
            st_name = fsm_sorted[max(0, f_idx)].state_name
        else:
            st_name = "UNKNOWN"

        t_arr.append(o.t)
        pos_w.append((ox, oy, o.z))
        tgt_w.append((tx, ty, tgt.z))
        fsm_states.append(st_name)

    pos_np = np.asarray(pos_w, dtype=float)
    tgt_np = np.asarray(tgt_w, dtype=float)
    err_vec = pos_np - tgt_np
    err_norm = np.linalg.norm(err_vec, axis=1)

    return {
        "t": np.asarray(t_arr, dtype=float),
        "pos": pos_np,
        "target": tgt_np,
        "err_vec": err_vec,
        "err_norm": err_norm,
        "fsm": np.asarray(fsm_states, dtype=object),
    }


# ---------------------------------------------------------------------------
# 6 Mandatory Validation Metrics
# ---------------------------------------------------------------------------


def compute_trajectory_metrics(
    tel: BagTelemetry,
    spawn_offset_xy: Tuple[float, float] = (-17.0, -9.0),
    station_keep_tol_m: float = 0.15,
    e2_benchmark_rmse_m: float = 0.10,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Metric 1: Trajectory & Station-Keeping RMSE (m)."""
    aligned = _aligned_trajectory_arrays(tel, spawn_offset_xy)
    if not aligned:
        return {
            "available": False,
            "num_samples": 0,
            "trajectory_rmse_m": None,
            "station_keeping_rmse_m": None,
        }, aligned

    err_vec = aligned["err_vec"]
    err_norm = aligned["err_norm"]
    fsm = aligned["fsm"]

    overall_rmse = float(np.sqrt(np.mean(err_norm ** 2)))
    axis_rmse = {
        "x_m": float(np.sqrt(np.mean(err_vec[:, 0] ** 2))),
        "y_m": float(np.sqrt(np.mean(err_vec[:, 1] ** 2))),
        "z_m": float(np.sqrt(np.mean(err_vec[:, 2] ** 2))),
    }

    per_state: Dict[str, Dict[str, Any]] = {}
    for st in sorted(set(fsm.tolist())):
        mask = fsm == st
        st_err = err_norm[mask]
        per_state[st] = {
            "num_samples": int(np.sum(mask)),
            "rmse_m": float(np.sqrt(np.mean(st_err ** 2))),
            "mean_error_m": float(np.mean(st_err)),
            "max_error_m": float(np.max(st_err)),
        }

    sk_mask = fsm == "STATION_KEEP"
    if np.any(sk_mask):
        sk_err = err_norm[sk_mask]
        sk_rmse = float(np.sqrt(np.mean(sk_err ** 2)))
        sk_success_rate = float(np.mean(sk_err <= station_keep_tol_m))
    else:
        # Fallback: evaluate steady-state tail (last 20% of trajectory) if FSM topic absent
        tail_n = max(1, len(err_norm) // 5)
        sk_err = err_norm[-tail_n:]
        sk_rmse = float(np.sqrt(np.mean(sk_err ** 2)))
        sk_success_rate = float(np.mean(sk_err <= station_keep_tol_m))

    metrics = {
        "available": True,
        "num_samples": int(len(err_norm)),
        "duration_s": float(aligned["t"][-1] - aligned["t"][0]) if len(aligned["t"]) > 1 else 0.0,
        "trajectory_rmse_m": round(overall_rmse, 5),
        "axis_rmse": {k: round(v, 5) for k, v in axis_rmse.items()},
        "mean_error_m": round(float(np.mean(err_norm)), 5),
        "max_error_m": round(float(np.max(err_norm)), 5),
        "station_keeping_rmse_m": round(sk_rmse, 5),
        "station_keeping_within_tol_pct": round(sk_success_rate * 100.0, 2),
        "meets_station_keep_tol": bool(sk_rmse < station_keep_tol_m),
        "meets_e2_benchmark_rmse": bool(sk_rmse < e2_benchmark_rmse_m),
        "per_fsm_state": per_state,
    }
    return metrics, aligned


def _nearest_forward_latency_ms(src_times: Sequence[float], dst_times: Sequence[float], max_gap_s: float = 0.5) -> List[float]:
    if not src_times or not dst_times:
        return []
    dst = np.sort(np.asarray(dst_times, dtype=float))
    latencies: List[float] = []
    for ts in src_times:
        idx = int(np.searchsorted(dst, ts, side="left"))
        if idx < len(dst):
            dt = float(dst[idx] - ts)
            if 0.0 <= dt <= max_gap_s:
                latencies.append(dt * 1000.0)
    return latencies


def compute_disturbance_and_latency_metrics(
    tel: BagTelemetry,
    aligned: Dict[str, np.ndarray],
    thrust_limit_n: float = 40.0,
    settling_band_m: float = 0.15,
    hold_duration_s: float = 1.0,
) -> Dict[str, Any]:
    """Metric 2: Disturbance Rejection (Settling Time & Saturation Rate) & Control Loop Latency."""
    settling_times: List[float] = []
    if aligned and len(aligned["t"]) > 2:
        t = aligned["t"]
        err = aligned["err_norm"]
        # Detect excursions where error rises above 2 * settling_band_m
        trigger_thresh = max(2.0 * settling_band_m, 0.25)
        i = 0
        n = len(err)
        while i < n:
            if err[i] >= trigger_thresh:
                t_start = float(t[i])
                settled_t: Optional[float] = None
                j = i + 1
                while j < n:
                    if err[j] <= settling_band_m:
                        # Check if it stays within band for hold_duration_s
                        k = j
                        while k < n and err[k] <= settling_band_m and (t[k] - t[j]) < hold_duration_s:
                            k += 1
                        if k < n and err[k] <= settling_band_m and (t[k] - t[j]) >= hold_duration_s:
                            settled_t = float(t[j] - t_start)
                            i = k
                            break
                        if k == n and (t[-1] - t[j]) >= 0.5 * hold_duration_s:
                            settled_t = float(t[j] - t_start)
                            i = n
                            break
                        j = k + 1
                    else:
                        j += 1
                if settled_t is not None:
                    settling_times.append(settled_t)
                else:
                    break
            i += 1

    # Thruster saturation rate
    sat_samples = 0
    total_thruster_samples = len(tel.thrusters)
    sat_thresh = 0.98 * thrust_limit_n
    for sample in tel.thrusters:
        if any(abs(v) >= sat_thresh for v in sample.thrusts):
            sat_samples += 1
    sat_rate_pct = (100.0 * sat_samples / total_thruster_samples) if total_thruster_samples > 0 else None

    # Control loop latency (odom -> cmd_wrench -> thrusters/pwm)
    odom_times = tel.odom_bag_times if tel.odom_bag_times else [o.t for o in tel.odom]
    thr_times = tel.thruster_bag_times if tel.thruster_bag_times else [th.t for th in tel.thrusters]
    lat_odom_to_cmd = _nearest_forward_latency_ms(odom_times, tel.cmd_wrench_times)
    lat_cmd_to_pwm = _nearest_forward_latency_ms(tel.cmd_wrench_times, thr_times)
    lat_end_to_end = _nearest_forward_latency_ms(odom_times, thr_times)

    def _lat_stats(vals: List[float]) -> Dict[str, Optional[float]]:
        if not vals:
            return {"mean_ms": None, "p95_ms": None, "max_ms": None}
        arr = np.asarray(vals, dtype=float)
        return {
            "mean_ms": round(float(np.mean(arr)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "max_ms": round(float(np.max(arr)), 3),
        }

    return {
        "settling_events_count": len(settling_times),
        "settling_time_mean_s": round(float(np.mean(settling_times)), 3) if settling_times else None,
        "settling_time_max_s": round(float(np.max(settling_times)), 3) if settling_times else None,
        "settling_band_m": settling_band_m,
        "thruster_saturation_rate_pct": round(sat_rate_pct, 3) if sat_rate_pct is not None else None,
        "thruster_limit_n": thrust_limit_n,
        "control_loop_latency": {
            "odom_to_cmd_wrench": _lat_stats(lat_odom_to_cmd),
            "cmd_wrench_to_thrusters": _lat_stats(lat_cmd_to_pwm),
            "end_to_end_odom_to_thrusters": _lat_stats(lat_end_to_end),
        },
    }


def _point_to_defect_distance(pt: np.ndarray, gt_entry: Dict[str, Any]) -> float:
    """Distance from point to ground-truth bounding box (0 if inside) or centroid."""
    if "bbox_min_m" in gt_entry and "bbox_max_m" in gt_entry:
        mn = np.asarray(gt_entry["bbox_min_m"], dtype=float)
        mx = np.asarray(gt_entry["bbox_max_m"], dtype=float)
        clamped = np.clip(pt, mn, mx)
        return float(np.linalg.norm(pt - clamped))
    center = np.asarray(gt_entry["position_m"], dtype=float)
    return float(np.linalg.norm(pt - center))


def compute_defect_metrics(
    tel: BagTelemetry,
    ground_truth_path: Optional[Path],
    spawn_offset_xy: Tuple[float, float] = (-17.0, -9.0),
    match_radius_m: float = 1.5,
    confidence_threshold: float = 0.5,
) -> Dict[str, Any]:
    """Metric 3: Defect Detection Accuracy / Recall (%) & False-Positive Rate."""
    gt_defects: List[Dict[str, Any]] = []
    if ground_truth_path is not None and ground_truth_path.is_file():
        gt_data = json.loads(ground_truth_path.read_text(encoding="utf-8"))
        gt_defects = list(gt_data.get("defects", []))

    total_messages = len(tel.defects)
    positive_msgs = [
        d for d in tel.defects
        if d.defect_type not in ("", "none", "clean", "background")
        and d.confidence >= confidence_threshold
    ]

    if not gt_defects:
        return {
            "available": False,
            "ground_truth_file": str(ground_truth_path) if ground_truth_path else None,
            "total_inspect_messages": total_messages,
            "positive_detections": len(positive_msgs),
            "recall_pct": None,
            "precision_pct": None,
            "false_positive_rate_pct": None,
        }

    matched_gt_ids: set[str] = set()
    tp_msgs = 0
    fp_msgs = 0
    loc_errors: List[float] = []
    per_class_gt: Dict[str, set[str]] = {}
    per_class_hit: Dict[str, set[str]] = {}

    for g in gt_defects:
        cls = str(g.get("class", "crack")).lower()
        per_class_gt.setdefault(cls, set()).add(str(g["id"]))
        per_class_hit.setdefault(cls, set())

    for det in positive_msgs:
        wx, wy = _to_world_xy(det.x, det.y, det.frame_id, spawn_offset_xy)
        pt = np.array([wx, wy, det.z], dtype=float)

        best_gt: Optional[Dict[str, Any]] = None
        best_dist = float("inf")
        for g in gt_defects:
            d_m = _point_to_defect_distance(pt, g)
            if d_m < best_dist:
                best_dist = d_m
                best_gt = g

        if best_gt is not None and best_dist <= match_radius_m:
            tp_msgs += 1
            gid = str(best_gt["id"])
            matched_gt_ids.add(gid)
            g_cls = str(best_gt.get("class", "crack")).lower()
            if det.defect_type == g_cls or g_cls == "crack":
                per_class_hit[g_cls].add(gid)
            loc_errors.append(best_dist)
        else:
            fp_msgs += 1

    total_gt = len(gt_defects)
    recall = (len(matched_gt_ids) / total_gt) * 100.0 if total_gt > 0 else 0.0
    precision = (tp_msgs / len(positive_msgs)) * 100.0 if positive_msgs else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = (fp_msgs / total_messages) * 100.0 if total_messages > 0 else 0.0

    per_class_recall = {
        cls: round((len(per_class_hit[cls]) / len(ids)) * 100.0, 2) if ids else 0.0
        for cls, ids in per_class_gt.items()
    }

    return {
        "available": True,
        "ground_truth_file": str(ground_truth_path),
        "total_ground_truth_defects": total_gt,
        "unique_defects_detected": len(matched_gt_ids),
        "detected_defect_ids": sorted(matched_gt_ids),
        "total_inspect_messages": total_messages,
        "positive_detections": len(positive_msgs),
        "true_positive_messages": tp_msgs,
        "false_positive_messages": fp_msgs,
        "recall_pct": round(recall, 2),
        "precision_pct": round(precision, 2),
        "f1_score_pct": round(f1, 2),
        "false_positive_rate_pct": round(fpr, 2),
        "mean_localization_error_m": round(float(np.mean(loc_errors)), 4) if loc_errors else None,
        "per_class_recall_pct": per_class_recall,
    }


def compute_obstacle_metrics(
    tel: BagTelemetry,
    ideal_standoff_m: float = 1.5,
    collision_distance_m: float = 0.35,
) -> Dict[str, Any]:
    """Metric 4: Obstacle Clearance & Collision Rate (%)."""
    all_ranges = [r.min_range_m for r in tel.ranges if math.isfinite(r.min_range_m)]
    sonar_ranges = [r.min_range_m for r in tel.ranges if r.source == "sonar" and math.isfinite(r.min_range_m)]
    lidar_ranges = [r.min_range_m for r in tel.ranges if r.source in ("lidar", "scan") and math.isfinite(r.min_range_m)]

    # Stand-off distances from /inspect_surface (or fallback to /sonar in inspection range [0.4, 3.0] m)
    standoffs = [
        d.standoff_distance for d in tel.defects
        if math.isfinite(d.standoff_distance) and 0.1 < d.standoff_distance < 6.0
    ]
    if not standoffs and sonar_ranges:
        standoffs = [r for r in sonar_ranges if 0.4 <= r <= 3.5]

    standoff_arr = np.asarray(standoffs, dtype=float) if standoffs else np.array([], dtype=float)
    standoff_dev = np.abs(standoff_arr - ideal_standoff_m) if len(standoff_arr) > 0 else np.array([], dtype=float)

    # Count distinct collision events (contiguous segments below collision_distance_m)
    sorted_ranges = sorted(tel.ranges, key=lambda r: r.t)
    collision_samples = 0
    collision_events = 0
    in_collision = False
    for r in sorted_ranges:
        if r.min_range_m < collision_distance_m:
            collision_samples += 1
            if not in_collision:
                collision_events += 1
                in_collision = True
        else:
            in_collision = False

    n_ranges = len(sorted_ranges)
    return {
        "available": n_ranges > 0 or len(standoff_arr) > 0,
        "num_range_samples": n_ranges,
        "min_clearance_m": round(float(min(all_ranges)), 4) if all_ranges else None,
        "min_sonar_clearance_m": round(float(min(sonar_ranges)), 4) if sonar_ranges else None,
        "min_lidar_clearance_m": round(float(min(lidar_ranges)), 4) if lidar_ranges else None,
        "ideal_standoff_m": ideal_standoff_m,
        "standoff_mean_m": round(float(np.mean(standoff_arr)), 4) if len(standoff_arr) > 0 else None,
        "standoff_mae_m": round(float(np.mean(standoff_dev)), 4) if len(standoff_dev) > 0 else None,
        "standoff_rmse_m": round(float(np.sqrt(np.mean(standoff_dev ** 2))), 4) if len(standoff_dev) > 0 else None,
        "collision_threshold_m": collision_distance_m,
        "collision_events": collision_events,
        "collision_sample_rate_pct": round((100.0 * collision_samples / n_ranges), 3) if n_ranges > 0 else 0.0,
        "had_collision": bool(collision_events > 0),
    }


def compute_energy_metrics(tel: BagTelemetry) -> Dict[str, Any]:
    """Metric 5: Control Effort / Energy Proxy E_proxy = sum_t sum_{i=1..8} tau_{i,t}^2 * dt."""
    if not tel.thrusters:
        return {
            "available": False,
            "num_samples": 0,
            "energy_proxy": None,
            "mean_power_proxy": None,
            "peak_thrust_n": None,
            "per_thruster_rms_n": [],
        }

    samples = sorted(tel.thrusters, key=lambda s: s.t)
    times = np.array([s.t for s in samples], dtype=float)
    n_ch = max(len(s.thrusts) for s in samples)
    mat = np.zeros((len(samples), n_ch), dtype=float)
    for idx, s in enumerate(samples):
        mat[idx, : len(s.thrusts)] = s.thrusts

    if len(times) > 1:
        dts = np.diff(times)
        median_dt = float(np.median(dts[dts > 0])) if np.any(dts > 0) else 0.02
        dts = np.clip(dts, 0.0, 1.0)
        dt_vec = np.append(dts, median_dt)
        total_duration = float(np.sum(dt_vec))
    else:
        dt_vec = np.array([0.02], dtype=float)
        total_duration = 0.02

    sum_sq = np.sum(mat ** 2, axis=1)
    energy_proxy = float(np.sum(sum_sq * dt_vec))
    mean_power = energy_proxy / max(total_duration, 1e-6)
    rms_per_thruster = np.sqrt(np.mean(mat ** 2, axis=0))

    return {
        "available": True,
        "num_samples": len(samples),
        "duration_s": round(total_duration, 3),
        "energy_proxy": round(energy_proxy, 3),
        "mean_power_proxy": round(mean_power, 3),
        "peak_thrust_n": round(float(np.max(np.abs(mat))), 4),
        "per_thruster_rms_n": [round(float(v), 4) for v in rms_per_thruster],
    }


def compute_sim2sim_gap(
    gazebo_metrics: Dict[str, Any],
    offline_metrics: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Metric 6: Sim-to-Sim Transfer Gap (Fossen Python env vs Gazebo Harmonic)."""
    if not offline_metrics:
        return {"available": False, "note": "Pass --offline-metrics <json> to compute Sim-to-Sim gap."}

    # Support nested schema (eval_with_dr / eval_no_dr) or flat dict
    off = offline_metrics
    if "eval_with_dr" in offline_metrics and isinstance(offline_metrics["eval_with_dr"], dict):
        off = offline_metrics["eval_with_dr"]
    elif "eval_no_dr" in offline_metrics and isinstance(offline_metrics["eval_no_dr"], dict):
        off = offline_metrics["eval_no_dr"]

    gz_rmse = gazebo_metrics.get("metric_1_trajectory", {}).get("station_keeping_rmse_m")
    off_rmse = off.get("station_keeping_rmse_m")

    gz_success = 100.0 if (
        gazebo_metrics.get("metric_1_trajectory", {}).get("meets_station_keep_tol")
        and not gazebo_metrics.get("metric_4_obstacle", {}).get("had_collision", False)
    ) else 0.0
    off_success = off.get("success_rate")
    off_success_pct = (off_success * 100.0) if (off_success is not None and off_success <= 1.0) else off_success

    gz_col_pct = 100.0 if gazebo_metrics.get("metric_4_obstacle", {}).get("had_collision", False) else 0.0
    off_col = off.get("collision_rate")
    off_col_pct = (off_col * 100.0) if (off_col is not None and off_col <= 1.0) else off_col

    rmse_gap = (gz_rmse - off_rmse) if (gz_rmse is not None and off_rmse is not None) else None
    rmse_ratio = (gz_rmse / off_rmse) if (gz_rmse is not None and off_rmse and off_rmse > 1e-6) else None
    success_gap = (off_success_pct - gz_success) if (off_success_pct is not None) else None
    collision_gap = (gz_col_pct - off_col_pct) if (off_col_pct is not None) else None

    return {
        "available": True,
        "offline_station_keeping_rmse_m": round(float(off_rmse), 5) if off_rmse is not None else None,
        "gazebo_station_keeping_rmse_m": gz_rmse,
        "station_keeping_rmse_gap_m": round(float(rmse_gap), 5) if rmse_gap is not None else None,
        "relative_rmse_ratio": round(float(rmse_ratio), 3) if rmse_ratio is not None else None,
        "offline_success_rate_pct": round(float(off_success_pct), 2) if off_success_pct is not None else None,
        "gazebo_trial_success_pct": gz_success,
        "success_rate_gap_pct": round(float(success_gap), 2) if success_gap is not None else None,
        "collision_rate_gap_pct": round(float(collision_gap), 2) if collision_gap is not None else None,
    }


def evaluate_telemetry(
    tel: BagTelemetry,
    world: str = "oil_rig",
    ground_truth_path: Optional[Path] = None,
    offline_metrics: Optional[Dict[str, Any]] = None,
    spawn_offset_xy: Optional[Tuple[float, float]] = None,
    thrust_limit_n: float = 40.0,
    ideal_standoff_m: float = 1.5,
    collision_distance_m: float = 0.35,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Run all 6 evaluation metrics on a BagTelemetry object."""
    defaults = WORLD_DEFAULTS.get(world, WORLD_DEFAULTS["oil_rig"])
    offset = spawn_offset_xy if spawn_offset_xy is not None else tuple(defaults["spawn_offset_xy"])
    gt_path = ground_truth_path if ground_truth_path is not None else defaults["ground_truth"]

    m1, aligned = compute_trajectory_metrics(tel, spawn_offset_xy=offset)
    m2 = compute_disturbance_and_latency_metrics(tel, aligned, thrust_limit_n=thrust_limit_n)
    m3 = compute_defect_metrics(tel, ground_truth_path=gt_path, spawn_offset_xy=offset)
    m4 = compute_obstacle_metrics(tel, ideal_standoff_m=ideal_standoff_m, collision_distance_m=collision_distance_m)
    m5 = compute_energy_metrics(tel)

    report: Dict[str, Any] = {
        "world": world,
        "spawn_offset_xy": list(offset),
        "metric_1_trajectory": m1,
        "metric_2_disturbance_latency": m2,
        "metric_3_defect_detection": m3,
        "metric_4_obstacle": m4,
        "metric_5_energy": m5,
    }
    report["metric_6_sim2sim_gap"] = compute_sim2sim_gap(report, offline_metrics)
    return report, aligned


# ---------------------------------------------------------------------------
# Plotting & Export Utilities
# ---------------------------------------------------------------------------


def generate_plots(
    tel: BagTelemetry,
    aligned: Dict[str, np.ndarray],
    report: Dict[str, Any],
    out_dir: Path,
    ground_truth_path: Optional[Path] = None,
) -> List[Path]:
    """Generate diagnostic plots for a single trial."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    # 1. 3D Trajectory Plot
    if aligned and len(aligned["pos"]) > 0:
        fig = plt.figure(figsize=(9, 7))
        ax = fig.add_subplot(111, projection="3d")
        pos = aligned["pos"]
        tgt = aligned["target"]
        ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], label="AUV Trajectory (/odom/filtered)", linewidth=1.8, color="#1f77b4")
        ax.plot(tgt[:, 0], tgt[:, 1], tgt[:, 2], "--", label="Target Path (/target_pose)", linewidth=1.2, color="#ff7f0e")
        ax.scatter(pos[0, 0], pos[0, 1], pos[0, 2], c="green", s=50, label="Start")
        ax.scatter(pos[-1, 0], pos[-1, 1], pos[-1, 2], c="black", s=50, marker="x", label="End")

        if ground_truth_path and ground_truth_path.is_file():
            gt = json.loads(ground_truth_path.read_text(encoding="utf-8")).get("defects", [])
            if gt:
                gt_pts = np.array([d["position_m"] for d in gt], dtype=float)
                ax.scatter(gt_pts[:, 0], gt_pts[:, 1], gt_pts[:, 2], c="red", s=30, marker="^", label="GT Defects")

        ax.set_xlabel("X World (m)")
        ax.set_ylabel("Y World (m)")
        ax.set_zlabel("Z Depth (m)")
        rmse = report["metric_1_trajectory"].get("trajectory_rmse_m")
        ax.set_title(f"3D Inspection Trajectory (RMSE = {rmse} m)")
        ax.legend(loc="best", fontsize=8)
        p1 = out_dir / "trajectory_3d.png"
        fig.tight_layout()
        fig.savefig(p1, dpi=150)
        plt.close(fig)
        saved.append(p1)

        # 2. Tracking Error & FSM Timeline
        fig, ax = plt.subplots(figsize=(10, 4.5))
        t_rel = aligned["t"] - aligned["t"][0]
        err = aligned["err_norm"]
        ax.plot(t_rel, err, color="#1f77b4", linewidth=1.5, label="3D Position Error (m)")
        ax.axhline(0.15, color="#2ca02c", linestyle="--", linewidth=1.1, label="Station-Keep Tol (0.15 m)")
        ax.axhline(0.10, color="#d62728", linestyle=":", linewidth=1.1, label="E2 Benchmark (0.10 m)")

        fsm = aligned["fsm"]
        state_colors = {"TRANSIT": "#e0f3ff", "INSPECT_SCAN": "#fff2cc", "STATION_KEEP": "#e2f0d9"}
        if len(fsm) > 1:
            start_i = 0
            for idx in range(1, len(fsm) + 1):
                if idx == len(fsm) or fsm[idx] != fsm[start_i]:
                    st = str(fsm[start_i])
                    if st in state_colors:
                        ax.axvspan(t_rel[start_i], t_rel[idx - 1], color=state_colors[st], alpha=0.45)
                    start_i = idx

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("3D Error (m)")
        ax.set_title("Trajectory Tracking Error & FSM Phases")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
        p2 = out_dir / "tracking_and_fsm.png"
        fig.tight_layout()
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        saved.append(p2)

    # 3. Thruster Control Effort & Obstacle Clearance
    if tel.thrusters or tel.ranges:
        fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=False)
        if tel.thrusters:
            samples = sorted(tel.thrusters, key=lambda s: s.t)
            t0 = samples[0].t
            ts = np.array([s.t - t0 for s in samples])
            power = np.array([sum(v * v for v in s.thrusts) for s in samples])
            axes[0].plot(ts, power, color="#9467bd", linewidth=1.2)
            e_proxy = report["metric_5_energy"].get("energy_proxy")
            axes[0].set_title(f"Instantaneous Control Effort (sum tau_i^2) | E_proxy = {e_proxy}")
            axes[0].set_ylabel("Sum Thrust^2 (N^2)")
            axes[0].set_xlabel("Time (s)")
            axes[0].grid(True, alpha=0.3)
        else:
            axes[0].text(0.5, 0.5, "No /thrusters/pwm samples", ha="center", va="center")

        if tel.ranges:
            rs = sorted(tel.ranges, key=lambda r: r.t)
            t0 = rs[0].t
            for src, color in [("sonar", "#1f77b4"), ("lidar", "#ff7f0e"), ("scan", "#2ca02c")]:
                pts = [(r.t - t0, r.min_range_m) for r in rs if r.source == src]
                if pts:
                    axes[1].plot([p[0] for p in pts], [p[1] for p in pts], label=src, color=color, linewidth=1.1)
            axes[1].axhline(1.5, color="green", linestyle="--", linewidth=1.0, label="Ideal Stand-off (1.5 m)")
            axes[1].axhline(0.35, color="red", linestyle=":", linewidth=1.0, label="Collision Threshold (0.35 m)")
            axes[1].set_title("Obstacle Clearance & Stand-off Distance")
            axes[1].set_ylabel("Min Range (m)")
            axes[1].set_xlabel("Time (s)")
            axes[1].grid(True, alpha=0.3)
            axes[1].legend(loc="upper right", fontsize=8)
        else:
            axes[1].text(0.5, 0.5, "No /sonar or /lidar/points samples", ha="center", va="center")

        p3 = out_dir / "thruster_and_clearance.png"
        fig.tight_layout()
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        saved.append(p3)

    return saved


def flatten_report_row(report: Dict[str, Any], label: str = "", scenario: str = "", controller: str = "") -> Dict[str, Any]:
    m1 = report.get("metric_1_trajectory", {})
    m2 = report.get("metric_2_disturbance_latency", {})
    m3 = report.get("metric_3_defect_detection", {})
    m4 = report.get("metric_4_obstacle", {})
    m5 = report.get("metric_5_energy", {})
    m6 = report.get("metric_6_sim2sim_gap", {})
    lat = m2.get("control_loop_latency", {}).get("end_to_end_odom_to_thrusters", {})
    return {
        "trial": label,
        "scenario": scenario,
        "controller": controller,
        "trajectory_rmse_m": m1.get("trajectory_rmse_m"),
        "station_keeping_rmse_m": m1.get("station_keeping_rmse_m"),
        "station_keeping_within_tol_pct": m1.get("station_keeping_within_tol_pct"),
        "settling_time_mean_s": m2.get("settling_time_mean_s"),
        "thruster_saturation_rate_pct": m2.get("thruster_saturation_rate_pct"),
        "control_latency_mean_ms": lat.get("mean_ms"),
        "defect_recall_pct": m3.get("recall_pct"),
        "defect_precision_pct": m3.get("precision_pct"),
        "defect_fpr_pct": m3.get("false_positive_rate_pct"),
        "min_clearance_m": m4.get("min_clearance_m"),
        "standoff_mae_m": m4.get("standoff_mae_m"),
        "collision_events": m4.get("collision_events"),
        "had_collision": m4.get("had_collision"),
        "energy_proxy": m5.get("energy_proxy"),
        "sim2sim_rmse_gap_m": m6.get("station_keeping_rmse_gap_m"),
    }


def aggregate_experiment_matrix(
    bags_root: Path,
    out_dir: Path,
    world: str = "oil_rig",
    ground_truth_path: Optional[Path] = None,
    offline_metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate all trials under <bags_root>/<scenario>/<controller>/<trial> and aggregate mean ± std."""
    out_dir.mkdir(parents=True, exist_ok=True)
    trial_rows: List[Dict[str, Any]] = []

    for scenario_dir in sorted(p for p in bags_root.iterdir() if p.is_dir()):
        scenario = scenario_dir.name
        for ctrl_dir in sorted(p for p in scenario_dir.iterdir() if p.is_dir()):
            controller = ctrl_dir.name
            for trial_entry in sorted(ctrl_dir.iterdir()):
                is_bag_dir = trial_entry.is_dir() and (
                    (trial_entry / "metadata.yaml").is_file()
                    or any(trial_entry.glob("*.db3"))
                    or any(trial_entry.glob("*.mcap"))
                )
                is_json = trial_entry.is_file() and trial_entry.suffix.lower() == ".json"
                if not (is_bag_dir or is_json):
                    continue
                tel = load_telemetry(trial_entry)
                rep, _ = evaluate_telemetry(
                    tel,
                    world=world,
                    ground_truth_path=ground_truth_path,
                    offline_metrics=offline_metrics,
                )
                trial_rows.append(
                    flatten_report_row(rep, label=trial_entry.name, scenario=scenario, controller=controller)
                )

    # Write per-trial CSV
    if trial_rows:
        csv_path = out_dir / "all_trials_metrics.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(trial_rows[0].keys()))
            writer.writeheader()
            writer.writerows(trial_rows)

    # Group by (scenario, controller)
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for row in trial_rows:
        groups.setdefault((row["scenario"], row["controller"]), []).append(row)

    numeric_cols = [
        "trajectory_rmse_m",
        "station_keeping_rmse_m",
        "settling_time_mean_s",
        "thruster_saturation_rate_pct",
        "control_latency_mean_ms",
        "defect_recall_pct",
        "defect_fpr_pct",
        "standoff_mae_m",
        "energy_proxy",
    ]

    summary_rows: List[Dict[str, Any]] = []
    for (scenario, controller), rows in sorted(groups.items()):
        entry: Dict[str, Any] = {
            "scenario": scenario,
            "controller": controller,
            "n_trials": len(rows),
            "collision_rate_pct": round(
                100.0 * sum(1 for r in rows if r.get("had_collision")) / max(1, len(rows)), 2
            ),
        }
        for col in numeric_cols:
            vals = [float(r[col]) for r in rows if r.get(col) is not None]
            if vals:
                entry[f"{col}_mean"] = round(float(np.mean(vals)), 4)
                entry[f"{col}_std"] = round(float(np.std(vals)), 4)
            else:
                entry[f"{col}_mean"] = None
                entry[f"{col}_std"] = None
        summary_rows.append(entry)

    # Save summary JSON & Markdown table
    summary_json = out_dir / "experiment_matrix_summary.json"
    summary_json.write_text(json.dumps({"trials": trial_rows, "summary": summary_rows}, indent=2), encoding="utf-8")

    md_lines = [
        "# Experiment Matrix Summary (Mean ± Std)",
        "",
        "| Scenario | Controller | Trials | Traj RMSE (m) | Station-Keep RMSE (m) | Settling (s) | Sat (%) | Recall (%) | Collision (%) | Energy Proxy |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    def _fmt(r: Dict[str, Any], key: str, dec: int = 3) -> str:
        m, s = r.get(f"{key}_mean"), r.get(f"{key}_std")
        if m is None:
            return "-"
        return f"{m:.{dec}f} ± {s:.{dec}f}"

    for r in summary_rows:
        md_lines.append(
            f"| {r['scenario']} | {r['controller']} | {r['n_trials']} | "
            f"{_fmt(r, 'trajectory_rmse_m')} | {_fmt(r, 'station_keeping_rmse_m')} | "
            f"{_fmt(r, 'settling_time_mean_s', 2)} | {_fmt(r, 'thruster_saturation_rate_pct', 1)} | "
            f"{_fmt(r, 'defect_recall_pct', 1)} | {r['collision_rate_pct']:.1f}% | "
            f"{_fmt(r, 'energy_proxy', 1)} |"
        )
    (out_dir / "experiment_matrix_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {"n_trials": len(trial_rows), "summary": summary_rows}


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate AUV inspection ROS 2 bags (6 mandatory metrics).")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--bag", type=str, help="Path to a single ros2 bag directory or JSON telemetry file")
    group.add_argument("--bags-dir", type=str, help="Root directory structured as <scenario>/<controller>/<trial>")
    parser.add_argument(
        "--world",
        type=str,
        default="oil_rig",
        choices=list(WORLD_DEFAULTS.keys()),
        help="Simulation world for default spawn offset and defect ground truth (default: oil_rig)",
    )
    parser.add_argument("--ground-truth", type=str, default=None, help="Override path to defect ground truth JSON")
    parser.add_argument("--offline-metrics", type=str, default=None, help="Path to offline RL eval JSON (Metric 6)")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for JSON/CSV/plots")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating PNG plots")
    args = parser.parse_args(argv)

    gt_path = Path(args.ground_truth) if args.ground_truth else None
    offline_data = (
        json.loads(Path(args.offline_metrics).read_text(encoding="utf-8"))
        if args.offline_metrics
        else None
    )

    if args.bags_dir:
        bags_root = Path(args.bags_dir)
        out_dir = Path(args.output_dir) if args.output_dir else (REPO_ROOT / "evaluation" / "results" / "matrix")
        res = aggregate_experiment_matrix(
            bags_root=bags_root,
            out_dir=out_dir,
            world=args.world,
            ground_truth_path=gt_path,
            offline_metrics=offline_data,
        )
        print(f"[Aggregate] Evaluated {res['n_trials']} trials -> {out_dir}")
        return

    bag_path = Path(args.bag)
    out_dir = Path(args.output_dir) if args.output_dir else (REPO_ROOT / "evaluation" / "results" / bag_path.stem)
    out_dir.mkdir(parents=True, exist_ok=True)

    tel = load_telemetry(bag_path)
    report, aligned = evaluate_telemetry(
        tel,
        world=args.world,
        ground_truth_path=gt_path,
        offline_metrics=offline_data,
    )

    metrics_json = out_dir / "metrics.json"
    metrics_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    row = flatten_report_row(report, label=bag_path.name)
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)

    plots: List[Path] = []
    if not args.no_plots:
        resolved_gt = gt_path if gt_path else WORLD_DEFAULTS[args.world]["ground_truth"]
        plots = generate_plots(tel, aligned, report, out_dir, ground_truth_path=resolved_gt)

    print(f"[Evaluate] Wrote {metrics_json} and {len(plots)} plot(s) to {out_dir}")
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
