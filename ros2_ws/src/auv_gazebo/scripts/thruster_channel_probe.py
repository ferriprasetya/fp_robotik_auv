#!/usr/bin/env python3
"""Pulse each Gazebo thruster bridge separately and summarize DVL response."""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import rclpy
from geometry_msgs.msg import TwistWithCovarianceStamped
from rclpy.node import Node
from std_msgs.msg import Float64


class ThrusterChannelProbe(Node):
    def __init__(self) -> None:
        super().__init__("thruster_channel_probe")
        self.channel_publishers = {
            index: self.create_publisher(Float64, f"/thrusters/cmd_{index}", 10)
            for index in range(1, 9)
        }
        self.samples: list[tuple[float, float, float]] = []
        self.subscription = self.create_subscription(
            TwistWithCovarianceStamped, "/dvl/vel", self._on_dvl, 50
        )

    def _on_dvl(self, message: TwistWithCovarianceStamped) -> None:
        linear = message.twist.twist.linear
        self.samples.append((linear.x, linear.y, linear.z))

    def publish_channel(self, active_channel: int | None, thrust: float) -> None:
        for index, publisher in self.channel_publishers.items():
            value = thrust if index == active_channel else 0.0
            publisher.publish(Float64(data=value))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=1.5, help="Pulse duration for each channel in wall seconds")
    parser.add_argument("--thrust", type=float, default=2.0, help="Command magnitude in newtons")
    parser.add_argument("--output", type=Path, required=True, help="CSV output path")
    args = parser.parse_args()

    rclpy.init()
    node = ThrusterChannelProbe()
    deadline = time.monotonic() + 5.0
    while rclpy.ok() and time.monotonic() < deadline and any(
        publisher.get_subscription_count() == 0 for publisher in node.channel_publishers.values()
    ):
        rclpy.spin_once(node, timeout_sec=0.05)
    missing = [
        f"/thrusters/cmd_{index}"
        for index, publisher in node.channel_publishers.items()
        if publisher.get_subscription_count() == 0
    ]
    if missing:
        node.get_logger().error(f"Missing bridge subscribers: {', '.join(missing)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("channel", "command_n", "dvl_samples", "mean_x_mps", "mean_y_mps", "mean_z_mps", "mean_speed_mps"))
        if not missing:
            for channel in range(1, 9):
                node.samples = []
                end = time.monotonic() + args.duration
                while rclpy.ok() and time.monotonic() < end:
                    node.publish_channel(channel, args.thrust)
                    rclpy.spin_once(node, timeout_sec=0.02)
                node.publish_channel(None, 0.0)
                for _ in range(10):
                    rclpy.spin_once(node, timeout_sec=0.02)
                samples = node.samples
                if samples:
                    means = tuple(sum(sample[axis] for sample in samples) / len(samples) for axis in range(3))
                    speed = math.sqrt(sum(value * value for value in means))
                    writer.writerow((channel, args.thrust, len(samples), *(f"{value:.8f}" for value in means), f"{speed:.8f}"))
                else:
                    writer.writerow((channel, args.thrust, 0, "", "", "", ""))
                output.flush()
                time.sleep(0.15)
    node.publish_channel(None, 0.0)
    node.get_logger().info(f"Recorded individual channel responses to {args.output}")
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
