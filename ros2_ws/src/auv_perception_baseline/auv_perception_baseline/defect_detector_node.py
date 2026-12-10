"""Defect Detector Node (PIC: Anggota 4).

Subscribes: /cam/rgb, /sonar, /odom/filtered
Publishes:  /inspect_surface (auv_interfaces/DefectDetection)
"""

import rclpy
from rclpy.node import Node


class DefectDetectorNode(Node):
    def __init__(self) -> None:
        super().__init__('defect_detector_node')
        self.get_logger().info('defect_detector_node initialized (stub)')


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DefectDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

