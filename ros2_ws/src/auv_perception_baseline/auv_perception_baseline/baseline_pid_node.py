"""Baseline 6-DOF PID + APF Controller Node (PIC: Anggota 4).

Subscribes: /odom/filtered, /sonar, /target_pose
Publishes:  /cmd_wrench (geometry_msgs/WrenchStamped)
"""

import rclpy
from rclpy.node import Node


class BaselinePidNode(Node):
    def __init__(self) -> None:
        super().__init__('baseline_pid_node')
        self.get_logger().info('baseline_pid_node initialized (stub)')


def main(args=None) -> None:
    rclpy.init(args=args)
    node = BaselinePidNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

