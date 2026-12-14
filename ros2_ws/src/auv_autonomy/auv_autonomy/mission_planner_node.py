"""Mission Planner Node (PIC: Anggota 7).

Manages close-range 3D inspection waypoints (~3.5-4.0 m standoff) around the underwater
oil rig legs (world X in [-15.4, 15.4], Y in [-30.4, 30.4]) with automatic stuck-recovery:
  1. Dive straight into the water from spawn world (-19.5, 0.0, 2.5) -> odom (0.0, 0.0, -5.8)
  2. Orbit continuously around all 4 sides of the rig, facing head-on into each side
     and pausing briefly in front of Crack_01..04.
  3. If the robot makes < 0.4 m net progress for 6 s (e.g. hooked on a diagonal brace due
     to EKF drift), automatically execute a 3.5 s radial-outward + upward unstick maneuver.

Subscribes: /odom/filtered
Publishes:  /target_pose
"""

import math
from typing import Optional, Tuple

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node


# Spawn is world (-19.5, 0.0, 2.5) -> odom (0.0, 0.0), so world_x = odom_x - 19.5.
# Rig center world (0.0, 0.0) -> odom (19.5, 0.0).
RIG_CENTER_ODOM = (19.5, 0.0)

# Waypoints in `odom` frame: (x, y, z, yaw_rad, dwell_sec)
# ~3.6-4.0 m standoff from outer rig faces (world X=±15.4, Y=±30.4): close enough for
# clear CIELAB crack/corrosion capture while leaving safe margin against EKF drift.
ORBIT_WAYPOINTS: Tuple[Tuple[float, float, float, float, float], ...] = (
    # West side (world X = -19.5..-18.7 -> odom X = 0.0..0.8), facing +X (yaw=0)
    (0.0,   0.0,  -5.8,  0.0,           0.0),  # 0: Dive entry
    (0.8,  -9.0,  -5.7,  0.0,           3.0),  # 1: Crack_03 inspection (-14.8, -9.0, -5.7)
    (0.3, -21.0,  -6.5,  0.0,           0.0),  # 2: West leg south
    (0.3, -34.2,  -7.0,  0.7854,        0.0),  # 3: SW corner
    # South side (world Y = -34.2), facing +Y (yaw=+pi/2)
    (13.0, -34.2, -7.0,  math.pi / 2,   0.0),  # 4: South side
    (26.0, -34.2, -7.0,  math.pi / 2,   0.0),  # 5: South side
    (38.7, -34.2, -7.0,  2.3562,        0.0),  # 6: SE corner
    # East side (world X = +18.7..+19.2 -> odom X = 38.2..38.7), facing -X (yaw=pi)
    (38.7, -21.0, -6.5,  math.pi,       0.0),  # 7: East leg south
    (38.2,  -9.0, -5.9,  math.pi,       3.0),  # 8: Crack_01 inspection (+14.8, -9.0, -5.9)
    (38.5,   0.0, -5.5,  math.pi,       0.0),  # 9: East center
    (38.2,   9.0, -5.2,  math.pi,       3.0),  # 10: Crack_02 inspection (+14.7, +9.0, -5.0)
    (38.7,  21.0, -6.5,  math.pi,       0.0),  # 11: East leg north
    (38.7,  34.2, -7.0, -2.3562,        0.0),  # 12: NE corner
    # North side (world Y = +34.2), facing -Y (yaw=-pi/2)
    (26.0,  34.2, -7.0, -math.pi / 2,   0.0),  # 13: North side
    (13.0,  34.2, -7.0, -math.pi / 2,   0.0),  # 14: North side
    (0.3,   34.2, -7.0, -0.7854,        0.0),  # 15: NW corner
    # Back along West side
    (0.3,   21.0, -6.5,  0.0,           0.0),  # 16: West leg north
    (0.8,    9.0, -6.2,  0.0,           3.0),  # 17: Crack_04 inspection (-14.8, +9.0, -6.3)
)


class MissionPlannerNode(Node):
    """Publishes close-range dive-and-orbit /target_pose waypoints with auto-unstick."""

    def __init__(self) -> None:
        super().__init__('mission_planner_node')
        self._accept_radius = float(self.declare_parameter('acceptance_radius_m', 2.2).value)
        self._stuck_timeout_s = float(self.declare_parameter('stuck_timeout_sec', 6.0).value)
        self._stuck_min_move_m = float(self.declare_parameter('stuck_min_move_m', 0.45).value)
        self._unstick_duration_s = float(self.declare_parameter('unstick_duration_sec', 3.5).value)

        self._wp_idx = 0
        self._dwell_start_ns: Optional[int] = None
        self._pos: Optional[Tuple[float, float, float]] = None

        # Stuck detection & recovery state
        self._progress_anchor_pos: Optional[Tuple[float, float, float]] = None
        self._progress_anchor_ns: Optional[int] = None
        self._unstick_until_ns: Optional[int] = None
        self._unstick_target: Optional[Tuple[float, float, float, float]] = None

        self._pub = self.create_publisher(PoseStamped, '/target_pose', 10)
        self.create_subscription(Odometry, '/odom/filtered', self._on_odom, 10)
        self.create_timer(0.1, self._publish_target)
        self.get_logger().info(
            f'Mission planner active: {len(ORBIT_WAYPOINTS)} inspection waypoints (~3.8m standoff, auto-unstick enabled)'
        )

    def _reset_stuck_tracker(self, pos: Tuple[float, float, float], now_ns: int) -> None:
        self._progress_anchor_pos = pos
        self._progress_anchor_ns = now_ns

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        pos = (p.x, p.y, p.z)
        self._pos = pos
        now_ns = self.get_clock().now().nanoseconds

        # If currently executing an unstick maneuver, wait until timer expires
        if self._unstick_until_ns is not None:
            if now_ns < self._unstick_until_ns:
                return
            self._unstick_until_ns = None
            self._unstick_target = None
            self._reset_stuck_tracker(pos, now_ns)
            self.get_logger().info(f'Unstick complete -> resuming waypoint {self._wp_idx}')

        wx, wy, wz, yaw, dwell_s = ORBIT_WAYPOINTS[self._wp_idx]
        dist = math.sqrt((p.x - wx) ** 2 + (p.y - wy) ** 2 + (p.z - wz) ** 2)

        if dist <= self._accept_radius:
            self._reset_stuck_tracker(pos, now_ns)
            if dwell_s > 0.0:
                if self._dwell_start_ns is None:
                    self._dwell_start_ns = now_ns
                    self.get_logger().info(
                        f'Inspecting waypoint {self._wp_idx} ({dwell_s:.1f}s station-keep)...'
                    )
                    return
                if (now_ns - self._dwell_start_ns) < int(dwell_s * 1e9):
                    return
            prev = self._wp_idx
            self._wp_idx = (self._wp_idx + 1) % len(ORBIT_WAYPOINTS)
            self._dwell_start_ns = None
            nx, ny, nz, _, _ = ORBIT_WAYPOINTS[self._wp_idx]
            self.get_logger().info(
                f'Reached waypoint {prev} -> advancing to {self._wp_idx}: ({nx:.1f}, {ny:.1f}, {nz:.1f})'
            )
            return

        # Monitor for physical snag/stuck while in transit underwater
        if p.z < -1.0:
            if self._progress_anchor_pos is None or self._progress_anchor_ns is None:
                self._reset_stuck_tracker(pos, now_ns)
            else:
                moved = math.sqrt(
                    (p.x - self._progress_anchor_pos[0]) ** 2
                    + (p.y - self._progress_anchor_pos[1]) ** 2
                    + (p.z - self._progress_anchor_pos[2]) ** 2
                )
                if moved >= self._stuck_min_move_m:
                    self._reset_stuck_tracker(pos, now_ns)
                elif (now_ns - self._progress_anchor_ns) >= int(self._stuck_timeout_s * 1e9):
                    # Back radially outward away from rig center + lift 1.5 m up
                    rx = p.x - RIG_CENTER_ODOM[0]
                    ry = p.y - RIG_CENTER_ODOM[1]
                    rnorm = max(math.hypot(rx, ry), 1e-3)
                    ux = p.x + 3.5 * (rx / rnorm)
                    uy = p.y + 3.5 * (ry / rnorm)
                    uz = min(p.z + 1.5, -2.5)
                    self._unstick_target = (ux, uy, uz, yaw)
                    self._unstick_until_ns = now_ns + int(self._unstick_duration_s * 1e9)
                    self.get_logger().warn(
                        f'Stuck detected near ({p.x:.1f}, {p.y:.1f}, {p.z:.1f})! '
                        f'Backing out to ({ux:.1f}, {uy:.1f}, {uz:.1f}) for {self._unstick_duration_s:.1f}s'
                    )

    def _publish_target(self) -> None:
        if self._unstick_target is not None:
            wx, wy, wz, yaw = self._unstick_target
        else:
            wx, wy, wz, yaw, _ = ORBIT_WAYPOINTS[self._wp_idx]

        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'odom'
        msg.pose.position.x = wx
        msg.pose.position.y = wy
        msg.pose.position.z = wz
        msg.pose.orientation.z = math.sin(0.5 * yaw)
        msg.pose.orientation.w = math.cos(0.5 * yaw)
        self._pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MissionPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
