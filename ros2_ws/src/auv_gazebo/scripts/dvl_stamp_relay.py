#!/usr/bin/env python3
"""Add the ROS simulation timestamp and agreed frame to raw Gazebo DVL data."""

import rclpy
from geometry_msgs.msg import TwistWithCovarianceStamped
from rclpy.node import Node


class DvlStampRelay(Node):
    def __init__(self) -> None:
        super().__init__("dvl_stamp_relay")
        self.declare_parameter("source_topic", "/dvl/vel_raw")
        self.declare_parameter("target_topic", "/dvl/vel")
        self.declare_parameter("frame_id", "dvl_link")
        self.source_topic = str(self.get_parameter("source_topic").value)
        self.target_topic = str(self.get_parameter("target_topic").value)
        self.frame_id = str(self.get_parameter("frame_id").value)
        self.publisher = self.create_publisher(TwistWithCovarianceStamped, self.target_topic, 10)
        self.subscription = self.create_subscription(
            TwistWithCovarianceStamped, self.source_topic, self.relay, 10
        )

    def relay(self, message: TwistWithCovarianceStamped) -> None:
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = self.frame_id
        self.publisher.publish(message)


def main() -> None:
    rclpy.init()
    node = DvlStampRelay()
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
