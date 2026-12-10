"""Mission Planner Node (PIC: Anggota 7).

Manages 3D inspection waypoints around the submerged pier and FSM transitions:
  TRANSIT -> INSPECT_SCAN -> STATION_KEEP (5s on defect detection)

Subscribes: /odom/filtered, /inspect_surface
Publishes:  /target_pose, /fsm/state, /mission/markers
"""

import rclpy
from rclpy.node import Node


class MissionPlannerNode(Node):
    def __init__(self) -> None:
        super().__init__('mission_planner_node')
        self.get_logger().info('mission_planner_node initialized (stub)')


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MissionPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

