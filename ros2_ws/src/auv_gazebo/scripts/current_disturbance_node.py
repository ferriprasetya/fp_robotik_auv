#!/usr/bin/env python3
"""Publish seeded ocean-current vectors for the Gazebo Hydrodynamics plugin."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import rclpy
from geometry_msgs.msg import Vector3
from rclpy.node import Node

from current_profile import CurrentProfile, vector_summary


class CurrentDisturbanceNode(Node):
    def __init__(self) -> None:
        super().__init__("current_disturbance")
        self.declare_parameter("scenario", "E1")
        self.declare_parameter("seed", 1)
        self.declare_parameter("trial_id", "trial_001")
        self.declare_parameter("knot_period_s", 8.0)
        self.declare_parameter("constant_speed_mps", 0.5)
        self.declare_parameter("constant_direction_deg", 90.0)
        self.declare_parameter("min_speed_mps", 0.2)
        self.declare_parameter("max_speed_mps", 0.6)
        self.declare_parameter("log_file", "~/.ros/auv_gazebo/current_profile.csv")
        self.scenario = str(self.get_parameter("scenario").value).upper()
        self.seed = int(self.get_parameter("seed").value)
        self.trial_id = str(self.get_parameter("trial_id").value)
        self.profile = CurrentProfile(
            self.scenario,
            self.seed,
            float(self.get_parameter("knot_period_s").value),
            float(self.get_parameter("constant_speed_mps").value),
            float(self.get_parameter("constant_direction_deg").value),
            float(self.get_parameter("min_speed_mps").value),
            float(self.get_parameter("max_speed_mps").value),
        )
        self.publisher = self.create_publisher(Vector3, "/environment/ocean_current", 10)
        self._start_ns: int | None = None
        self._last_log_ns = -1_000_000_000
        raw_path = str(self.get_parameter("log_file").value)
        self._csv = None
        self._writer = None
        if raw_path:
            path = Path(os.path.expandvars(os.path.expanduser(raw_path)))
            path.parent.mkdir(parents=True, exist_ok=True)
            self._csv = path.open("w", encoding="utf-8", newline="")
            self._writer = csv.writer(self._csv)
            self._writer.writerow(("sim_time_s", "scenario", "trial_id", "seed", "speed_mps", "direction_deg", "current_x_mps", "current_y_mps", "current_z_mps"))
            self._csv.flush()
        self.timer = self.create_timer(0.1, self.publish_current)
        self.get_logger().info(f"Current scenario {self.scenario}, seed {self.seed}, trial {self.trial_id}")

    def publish_current(self) -> None:
        now_ns = self.get_clock().now().nanoseconds
        if self._start_ns is None:
            self._start_ns = now_ns
        sim_time_s = max(0.0, (now_ns - self._start_ns) / 1e9)
        vector = self.profile.vector(sim_time_s)
        message = Vector3(x=vector[0], y=vector[1], z=vector[2])
        self.publisher.publish(message)
        if self._writer is not None and now_ns - self._last_log_ns >= 1_000_000_000:
            speed, direction = vector_summary(vector)
            self._writer.writerow((f"{sim_time_s:.3f}", self.scenario, self.trial_id, self.seed, f"{speed:.6f}", f"{direction:.3f}", *(f"{value:.6f}" for value in vector)))
            self._csv.flush()
            self._last_log_ns = now_ns

    def destroy_node(self) -> bool:
        if self._csv is not None:
            self._csv.close()
        return super().destroy_node()


def main() -> None:
    rclpy.init()
    node = CurrentDisturbanceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
