"""RL Policy Inference Node (PIC: Anggota 7).

Runs ONNX Runtime inference on models/inspect_policy.onnx to map
24-dim /rl/observation -> 4-dim action -> /cmd_wrench.
"""

import rclpy
from rclpy.node import Node


class RlPolicyNode(Node):
    def __init__(self) -> None:
        super().__init__('rl_policy_node')
        self.get_logger().info('rl_policy_node initialized (stub)')


def main(args=None) -> None:
    rclpy.init(args=args)
    node = RlPolicyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

