"""Sensor Processor Node (PIC: Anggota 7).

Compresses 3D Multibeam Sonar into 15 distance sectors (3 elevation x 5 azimuth)
and computes relative target pose in body frame via tf2_ros.

Subscribes: /odom/filtered, /sonar, /target_pose
Publishes:  /rl/observation (std_msgs/Float32MultiArray, 24-dim)
"""

import rclpy
from rclpy.node import Node


class SensorProcessorNode(Node):
    def __init__(self) -> None:
        super().__init__('sensor_processor_node')
        self.get_logger().info('sensor_processor_node initialized (stub)')


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SensorProcessorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

