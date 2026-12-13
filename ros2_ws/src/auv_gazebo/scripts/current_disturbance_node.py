#!/usr/bin/env python3
"""Publish seeded ocean-current vectors for the Gazebo Hydrodynamics plugin.

Supports both the baseline E1-E4 CurrentProfile and DAVE-inspired offshore
physics (depth-stratified current + Gauss-Markov turbulence + 3D wave orbitals)
via the `offshore_physics` parameter.
"""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path

import rclpy
from geometry_msgs.msg import Vector3
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import FluidPressure

from current_profile import CurrentProfile, vector_summary
from dave_offshore_current import DaveOffshoreCurrentModel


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
        self.declare_parameter("offshore_physics", False)
        self.declare_parameter("java_sea_preset", "")
        self.declare_parameter("wave_amplitude_m", 0.35)
        self.declare_parameter("wave_period_s", 6.5)
        self.declare_parameter("turbulence_amp", 0.08)
        self.declare_parameter("default_depth_z", -3.65)
        self.declare_parameter("log_file", "~/.ros/auv_gazebo/current_profile.csv")

        self.scenario = str(self.get_parameter("scenario").value).upper()
        self.seed = int(self.get_parameter("seed").value)
        self.trial_id = str(self.get_parameter("trial_id").value)
        self.offshore_physics = bool(self.get_parameter("offshore_physics").value)
        self.java_sea_preset = str(self.get_parameter("java_sea_preset").value).strip()
        if self.java_sea_preset:
            self.offshore_physics = True
        self._current_depth_z = float(self.get_parameter("default_depth_z").value)

        if self.offshore_physics:
            self.offshore_model = DaveOffshoreCurrentModel(
                scenario=self.scenario,
                seed=self.seed,
                knot_period_s=float(self.get_parameter("knot_period_s").value),
                constant_speed_mps=float(self.get_parameter("constant_speed_mps").value),
                constant_direction_deg=float(self.get_parameter("constant_direction_deg").value),
                min_speed_mps=float(self.get_parameter("min_speed_mps").value),
                max_speed_mps=float(self.get_parameter("max_speed_mps").value),
                wave_amplitude_m=float(self.get_parameter("wave_amplitude_m").value),
                wave_period_s=float(self.get_parameter("wave_period_s").value),
                turbulence_amp=float(self.get_parameter("turbulence_amp").value),
                java_sea_preset=self.java_sea_preset,
            )
            self.profile = None
            self.create_subscription(
                FluidPressure, "/depth", self._on_depth, qos_profile_sensor_data
            )
            self.create_subscription(Odometry, "/odom/filtered", self._on_odom, 10)
        else:
            self.offshore_model = None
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
            self._writer.writerow((
                "sim_time_s", "scenario", "trial_id", "seed",
                "speed_mps", "direction_deg",
                "current_x_mps", "current_y_mps", "current_z_mps",
            ))
            self._csv.flush()
        self.timer = self.create_timer(0.1, self.publish_current)
        mode_tag = "DAVE offshore (stratified+GM+waves)" if self.offshore_physics else "baseline"
        self.get_logger().info(
            f"Current scenario {self.scenario} [{mode_tag}], seed {self.seed}, trial {self.trial_id}"
        )

    def _on_depth(self, msg: FluidPressure) -> None:
        if math.isfinite(msg.fluid_pressure) and msg.fluid_pressure > 101325.0:
            self._current_depth_z = -(msg.fluid_pressure - 101325.0) / (1025.0 * 9.81)

    def _on_odom(self, msg: Odometry) -> None:
        z = msg.pose.pose.position.z
        if math.isfinite(z):
            self._current_depth_z = float(z)

    def publish_current(self) -> None:
        now_ns = self.get_clock().now().nanoseconds
        if self._start_ns is None:
            self._start_ns = now_ns
        sim_time_s = max(0.0, (now_ns - self._start_ns) / 1e9)
        if self.offshore_model is not None:
            vector = self.offshore_model.vector(sim_time_s, depth_z_enu=self._current_depth_z)
        else:
            vector = self.profile.vector(sim_time_s)
        message = Vector3(x=vector[0], y=vector[1], z=vector[2])
        self.publisher.publish(message)
        if self._writer is not None and now_ns - self._last_log_ns >= 1_000_000_000:
            speed, direction = vector_summary(vector)
            self._writer.writerow((
                f"{sim_time_s:.3f}", self.scenario, self.trial_id, self.seed,
                f"{speed:.6f}", f"{direction:.3f}", *(f"{value:.6f}" for value in vector),
            ))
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
