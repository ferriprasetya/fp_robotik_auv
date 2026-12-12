#!/usr/bin/env python3
"""Record the relayed DVL response for environment-only current experiments."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import rclpy
from geometry_msgs.msg import TwistWithCovarianceStamped
from rclpy.node import Node


class RobotResponseRecorder(Node):
    def __init__(self) -> None:
        super().__init__("robot_response_recorder")
        self.declare_parameter("input_topic", "/dvl/vel")
        self.declare_parameter("output_file", "~/.ros/auv_gazebo/robot_response.csv")
        self.input_topic = str(self.get_parameter("input_topic").value)
        output_file = Path(os.path.expandvars(os.path.expanduser(str(self.get_parameter("output_file").value))))
        output_file.parent.mkdir(parents=True, exist_ok=True)
        self._file = output_file.open("w", encoding="utf-8", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(("sim_time_s", "frame_id", "linear_x_mps", "linear_y_mps", "linear_z_mps", "angular_x_radps", "angular_y_radps", "angular_z_radps"))
        self._file.flush()
        self.subscription = self.create_subscription(
            TwistWithCovarianceStamped, self.input_topic, self.record, 50
        )
        self.get_logger().info(f"Recording {self.input_topic} to {output_file}")

    def record(self, message: TwistWithCovarianceStamped) -> None:
        stamp = message.header.stamp
        sim_time_s = stamp.sec + stamp.nanosec / 1e9
        twist = message.twist.twist
        self._writer.writerow((
            f"{sim_time_s:.9f}", message.header.frame_id,
            f"{twist.linear.x:.8f}", f"{twist.linear.y:.8f}", f"{twist.linear.z:.8f}",
            f"{twist.angular.x:.8f}", f"{twist.angular.y:.8f}", f"{twist.angular.z:.8f}",
        ))
        self._file.flush()

    def destroy_node(self) -> bool:
        self._file.close()
        return super().destroy_node()


def main() -> None:
    rclpy.init()
    node = RobotResponseRecorder()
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
