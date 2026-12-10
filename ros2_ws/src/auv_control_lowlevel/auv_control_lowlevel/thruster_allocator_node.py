"""Thruster Allocator Node (PIC: Anggota 3).

Maps 6-DOF wrench (/cmd_wrench) to 8 BlueROV2 Heavy thrusters (/thrusters/pwm)
via Thruster Allocation Matrix (TAM) + inner-loop Roll/Pitch attitude stabilization.
"""

import rclpy
from rclpy.node import Node


class ThrusterAllocatorNode(Node):
    def __init__(self) -> None:
        super().__init__('thruster_allocator_node')
        self.get_logger().info('thruster_allocator_node initialized (stub)')


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ThrusterAllocatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

