"""EKF Sensor Fusion Node (PIC: Anggota 3).

Subscribes:
  - /imu/data (sensor_msgs/Imu)
  - /dvl/vel (geometry_msgs/TwistWithCovarianceStamped)
  - /depth (sensor_msgs/FluidPressure or PoseWithCovarianceStamped)

Publishes:
  - /odom/filtered (nav_msgs/Odometry)
"""

import rclpy
from rclpy.node import Node


class EkfFusionNode(Node):
    def __init__(self) -> None:
        super().__init__('ekf_fusion_node')
        self.get_logger().info('ekf_fusion_node initialized (stub)')


def main(args=None) -> None:
    rclpy.init(args=args)
    node = EkfFusionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

