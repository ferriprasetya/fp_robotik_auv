#!/usr/bin/env python3
"""Apply a balanced T1–T4 surge pulse, then publish zero thrust."""

import argparse
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64


class SurgeProbe(Node):
    def __init__(self) -> None:
        super().__init__("thruster_surge_probe")
        self.channels = {
            1: self.create_publisher(Float64, "/thrusters/cmd_1", 10),
            2: self.create_publisher(Float64, "/thrusters/cmd_2", 10),
            3: self.create_publisher(Float64, "/thrusters/cmd_3", 10),
            4: self.create_publisher(Float64, "/thrusters/cmd_4", 10),
        }

    def publish_pattern(self, thrust_n: float) -> None:
        signs = (1.0, 1.0, -1.0, -1.0)
        for channel, sign in zip(self.channels.values(), signs):
            channel.publish(Float64(data=sign * thrust_n))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=5.0, help="Pulse duration in wall seconds")
    parser.add_argument("--thrust", type=float, default=1.0, help="Magnitude per horizontal thruster in newtons")
    args = parser.parse_args()

    rclpy.init()
    node = SurgeProbe()
    deadline = time.monotonic() + 5.0
    while rclpy.ok() and time.monotonic() < deadline and any(pub.get_subscription_count() == 0 for pub in node.channels.values()):
        rclpy.spin_once(node, timeout_sec=0.05)
    missing = [topic for topic, pub in zip((f"/thrusters/cmd_{i}" for i in range(1, 5)), node.channels.values()) if pub.get_subscription_count() == 0]
    if missing:
        node.get_logger().error(f"No bridge subscriber on {missing}")
    else:
        end = time.monotonic() + args.duration
        while rclpy.ok() and time.monotonic() < end:
            node.publish_pattern(args.thrust)
            rclpy.spin_once(node, timeout_sec=0.02)
    for _ in range(10):
        node.publish_pattern(0.0)
        rclpy.spin_once(node, timeout_sec=0.02)
    node.get_logger().info(f"Published balanced surge pattern for {args.duration:.2f} wall s; reset to zero")
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
