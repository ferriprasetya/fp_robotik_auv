"""Unit & integration tests for Anggota 8 evaluation suite (`evaluate_bag.py`)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "evaluation" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import evaluate_bag as eb  # noqa: E402


def _make_synthetic_telemetry() -> eb.BagTelemetry:
    """Create deterministic synthetic telemetry exercising all 6 validation metrics."""
    tel = eb.BagTelemetry(metadata={"synthetic": True})

    # Spawn offset for oil_rig is (-17.0, -9.0)
    # 10 seconds at 10 Hz (100 samples)
    # Phase 1 (0..3s): TRANSIT — error decays from 0.50 m -> 0.05 m (settling time ~2.0s)
    # Phase 2 (3..5s): INSPECT_SCAN — error ~0.04 m
    # Phase 3 (5..10s): STATION_KEEP — error ~0.05 m (< 0.10 m benchmark & < 0.15 m tol)
    dt = 0.1
    for i in range(100):
        t = i * dt
        if t < 3.0:
            err_x = 0.50 * math.exp(-1.1 * t)
            state, state_name = 0, "TRANSIT"
        elif t < 5.0:
            err_x = 0.04
            state, state_name = 1, "INSPECT_SCAN"
        else:
            err_x = 0.05
            state, state_name = 2, "STATION_KEEP"

        # Target in world frame: (-15.5, -9.0, -6.0)
        # In odom frame, robot at target + err_x is: (1.5 + err_x, 0.0, -6.0)
        tel.odom.append(eb.OdomSample(t=t, x=1.5 + err_x, y=0.0, z=-6.0, frame_id="odom"))
        tel.targets.append(eb.TargetSample(t=t, x=-15.5, y=-9.0, z=-6.0, frame_id="world"))
        tel.fsm.append(eb.FsmSample(t=t, state=state, state_name=state_name, waypoint_index=1, total_waypoints=5))

        # Control loop timestamps: odom -> +4ms cmd_wrench -> +2ms thrusters (6ms total)
        tel.odom_bag_times.append(t)
        tel.cmd_wrench_times.append(t + 0.004)
        tel.thruster_bag_times.append(t + 0.006)

        # 8 thrusters: 5.0 N each -> sum(tau^2) = 8 * 25 = 200 N^2
        # Saturate 5 samples (>= 39.2 N) -> 5% saturation rate
        thrusts = [40.0] + [5.0] * 7 if i < 5 else [5.0] * 8
        tel.thrusters.append(eb.ThrusterSample(t=t + 0.006, thrusts=thrusts))

        # Sonar / LiDAR ranges: stand-off ~1.55 m, no collision (>= 0.35 m)
        tel.ranges.append(eb.RangeSample(t=t, min_range_m=1.55, source="sonar"))
        tel.ranges.append(eb.RangeSample(t=t, min_range_m=1.40, source="lidar"))

    # Defect detections:
    # 1 true positive near crack_03 [-14.7567, -8.9947, -5.6716]
    # 1 true positive near crack_04 [-14.8185, 8.9888, -6.2588]
    # 1 false positive far away [0.0, 0.0, -20.0]
    # 1 negative ("none") frame
    tel.defects.append(
        eb.DefectSample(t=5.2, defect_type="crack", confidence=0.92, x=-14.70, y=-9.00, z=-5.70, standoff_distance=1.52)
    )
    tel.defects.append(
        eb.DefectSample(t=6.0, defect_type="crack", confidence=0.88, x=-14.80, y=9.00, z=-6.20, standoff_distance=1.48)
    )
    tel.defects.append(
        eb.DefectSample(t=7.0, defect_type="crack", confidence=0.75, x=0.0, y=0.0, z=-20.0, standoff_distance=2.10)
    )
    tel.defects.append(
        eb.DefectSample(t=8.0, defect_type="none", confidence=0.99, x=0.0, y=0.0, z=0.0, standoff_distance=1.50)
    )
    return tel


def test_oil_rig_ground_truth_valid() -> None:
    gt_path = REPO_ROOT / "evaluation" / "config" / "oil_rig_defect_ground_truth.json"
    assert gt_path.is_file()
    data = json.loads(gt_path.read_text(encoding="utf-8"))
    assert data["world"] == "oil_rig.sdf"
    assert len(data["defects"]) == 15
    ids = [d["id"] for d in data["defects"]]
    assert ids[0] == "crack_01" and ids[-1] == "crack_15"


def test_rviz_config_is_valid_yaml() -> None:
    rviz_path = REPO_ROOT / "evaluation" / "rviz" / "inspection_monitor.rviz"
    assert rviz_path.is_file()
    parsed = yaml.safe_load(rviz_path.read_text(encoding="utf-8"))
    assert "Visualization Manager" in parsed
    displays = parsed["Visualization Manager"]["Displays"]
    topics = {
        d.get("Topic", {}).get("Value")
        for d in displays
        if isinstance(d.get("Topic"), dict)
    }
    for required in ("/odom/filtered", "/target_pose", "/scan", "/lidar/points", "/sonar", "/mission/markers", "/cam/rgb"):
        assert required in topics


def test_all_six_metrics_synthetic() -> None:
    tel = _make_synthetic_telemetry()
    offline = {
        "eval_with_dr": {
            "station_keeping_rmse_m": 0.03,
            "success_rate": 0.95,
            "collision_rate": 0.0,
        }
    }
    report, aligned = eb.evaluate_telemetry(tel, world="oil_rig", offline_metrics=offline)

    # Metric 1: Trajectory & Station-Keeping RMSE
    m1 = report["metric_1_trajectory"]
    assert m1["available"] is True
    assert m1["num_samples"] == 100
    assert m1["station_keeping_rmse_m"] == pytest.approx(0.05, abs=1e-4)
    assert m1["meets_e2_benchmark_rmse"] is True
    assert m1["station_keeping_within_tol_pct"] == 100.0

    # Metric 2: Disturbance Rejection & Control Loop Latency
    m2 = report["metric_2_disturbance_latency"]
    assert m2["settling_events_count"] >= 1
    assert 0.5 <= m2["settling_time_mean_s"] <= 2.0
    assert m2["thruster_saturation_rate_pct"] == pytest.approx(5.0, abs=1e-3)
    assert m2["control_loop_latency"]["odom_to_cmd_wrench"]["mean_ms"] == pytest.approx(4.0, abs=0.2)
    assert m2["control_loop_latency"]["end_to_end_odom_to_thrusters"]["mean_ms"] == pytest.approx(6.0, abs=0.2)

    # Metric 3: Defect Detection Recall & FPR
    m3 = report["metric_3_defect_detection"]
    assert m3["available"] is True
    assert m3["total_ground_truth_defects"] == 15
    assert m3["unique_defects_detected"] == 2
    assert m3["recall_pct"] == pytest.approx(2 / 15 * 100.0, abs=0.05)
    assert m3["precision_pct"] == pytest.approx(2 / 3 * 100.0, abs=0.05)
    assert m3["false_positive_rate_pct"] == pytest.approx(25.0, abs=0.05)

    # Metric 4: Obstacle Clearance & Collision
    m4 = report["metric_4_obstacle"]
    assert m4["min_clearance_m"] == pytest.approx(1.40, abs=1e-4)
    assert m4["had_collision"] is False
    assert m4["collision_events"] == 0

    # Metric 5: Energy Proxy (95 * 200 * 0.1 + 5 * (1600 + 175) * 0.1 = 1900 + 887.5 = 2787.5)
    m5 = report["metric_5_energy"]
    assert m5["available"] is True
    assert m5["energy_proxy"] == pytest.approx(2787.5, rel=0.02)

    # Metric 6: Sim-to-Sim Transfer Gap
    m6 = report["metric_6_sim2sim_gap"]
    assert m6["available"] is True
    assert m6["station_keeping_rmse_gap_m"] == pytest.approx(0.02, abs=1e-4)


def test_cli_single_and_batch_aggregation(tmp_path: Path) -> None:
    tel = _make_synthetic_telemetry()
    raw = {
        "metadata": tel.metadata,
        "odom": [vars(x) for x in tel.odom],
        "targets": [vars(x) for x in tel.targets],
        "fsm": [vars(x) for x in tel.fsm],
        "defects": [vars(x) for x in tel.defects],
        "thrusters": [vars(x) for x in tel.thrusters],
        "ranges": [vars(x) for x in tel.ranges],
        "cmd_wrench_times": tel.cmd_wrench_times,
        "odom_bag_times": tel.odom_bag_times,
        "thruster_bag_times": tel.thruster_bag_times,
    }

    # Test single-file CLI with plots
    bag_json = tmp_path / "trial_01.json"
    bag_json.write_text(json.dumps(raw), encoding="utf-8")
    out_single = tmp_path / "out_single"

    subprocess.check_call([
        sys.executable,
        str(SCRIPTS_DIR / "evaluate_bag.py"),
        "--bag", str(bag_json),
        "--world", "oil_rig",
        "--output-dir", str(out_single),
    ])
    assert (out_single / "metrics.json").is_file()
    assert (out_single / "summary.csv").is_file()
    assert (out_single / "trajectory_3d.png").is_file()
    assert (out_single / "tracking_and_fsm.png").is_file()
    assert (out_single / "thruster_and_clearance.png").is_file()

    # Test batch aggregation CLI
    bags_root = tmp_path / "bags"
    for scen in ("E1", "E2"):
        for ctrl in ("sac", "pid"):
            d = bags_root / scen / ctrl
            d.mkdir(parents=True)
            (d / "trial_01.json").write_text(json.dumps(raw), encoding="utf-8")
            (d / "trial_02.json").write_text(json.dumps(raw), encoding="utf-8")

    out_matrix = tmp_path / "out_matrix"
    subprocess.check_call([
        sys.executable,
        str(SCRIPTS_DIR / "evaluate_bag.py"),
        "--bags-dir", str(bags_root),
        "--world", "oil_rig",
        "--output-dir", str(out_matrix),
    ])
    assert (out_matrix / "all_trials_metrics.csv").is_file()
    assert (out_matrix / "experiment_matrix_summary.json").is_file()
    assert (out_matrix / "experiment_matrix_summary.md").is_file()
    md = (out_matrix / "experiment_matrix_summary.md").read_text(encoding="utf-8")
    assert "| E1 | sac | 2 |" in md
    assert "| E2 | pid | 2 |" in md

