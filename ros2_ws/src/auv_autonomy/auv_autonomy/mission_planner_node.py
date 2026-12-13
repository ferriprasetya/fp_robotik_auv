"""Mission Planner Node (PIC: Anggota 7).

Manages 3D inspection waypoints for oil_rig.sdf (Crack_01..15 + conductor pipe bay)
and submerged_pier.sdf, plus FSM transitions:
  TRANSIT (0) -> INSPECT_SCAN (1) -> STATION_KEEP (2, 5.0s on defect detection)

Handles the REP-103 odom <-> world frame offset contract:
  odom (x, y) is initialized at (0, 0) relative to (spawn_x, spawn_y), while z is absolute.

Subscribes: /odom/filtered, /inspect_surface
Publishes:  /target_pose, /fsm/state, /mission/markers
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from math import atan2, cos, hypot, pi, sin
from pathlib import Path
from typing import List, Optional, Tuple

from auv_interfaces.msg import DefectDetection, MissionState
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray


# Default Crack_01..15 coordinates in world frame (from oil_rig_defect_ground_truth.json)
# Ordered for a smooth, collision-free 3D tour starting near spawn (-17.0, -9.0, -6.0)
DEFAULT_OIL_RIG_DEFECTS_WORLD: List[Tuple[str, float, float, float]] = [
    ('crack_03', -14.7567, -8.9947, -5.6716),
    ('crack_07', -15.6835, -9.0068, -14.9412),
    ('crack_11', -16.5490, -9.0042, -23.5873),
    ('crack_15', -17.6066, -9.0006, -34.1416),
    ('crack_12', -16.7413, 8.9969, -25.4954),
    ('crack_08', -15.5496, 8.9899, -13.6108),
    ('crack_04', -14.8185, 8.9888, -6.2588),
    ('crack_02', 14.6880, 9.0038, -4.9921),
    ('crack_06', 15.5283, 8.9889, -13.3858),
    ('crack_10', 16.7106, 9.0039, -25.2041),
    ('crack_14', 17.3715, 9.0064, -31.8250),
    ('crack_13', 17.5577, -9.0060, -33.6719),
    ('crack_09', 16.4892, -9.0002, -22.9970),
    ('crack_05', 15.9087, -9.0136, -17.1865),
    ('crack_01', 14.7779, -9.0103, -5.8865),
]

# Tight conductor pipe bay corridor waypoints in world frame (x=4.75, y=13..21)
DEFAULT_PIPE_GAP_WORLD: List[Tuple[str, float, float, float, float]] = [
    ('pipe_gap_entry', 4.75, 11.8, -8.0, pi / 2.0),
    ('pipe_gap_mid', 4.75, 16.6, -8.2, pi / 2.0),
    ('pipe_gap_exit', 7.25, 16.6, -8.4, 0.0),
]


@dataclass
class Waypoint:
    label: str
    x: float  # odom frame
    y: float  # odom frame
    z: float  # absolute depth (z < 0)
    yaw: float  # desired heading in odom/world ENU (rad)


def _yaw_to_quat(yaw: float) -> Tuple[float, float, float, float]:
    half = 0.5 * yaw
    return (0.0, 0.0, sin(half), cos(half))


class MissionPlannerNode(Node):
    def __init__(self) -> None:
        super().__init__('mission_planner_node')

        self.declare_parameter('world_mode', 'oil_rig')
        self.declare_parameter('spawn_x', -17.0)
        self.declare_parameter('spawn_y', -9.0)
        self.declare_parameter('standoff_distance', 1.5)
        self.declare_parameter('leg_radius', 0.6)
        self.declare_parameter('station_keep_duration', 5.0)
        self.declare_parameter('inspect_radius', 2.5)
        self.declare_parameter('waypoint_tolerance', 0.50)
        self.declare_parameter('waypoint_dwell_sec', 2.0)
        self.declare_parameter('defect_confidence_threshold', 0.55)
        self.declare_parameter('defect_cooldown_sec', 12.0)
        self.declare_parameter('loop_mission', True)
        self.declare_parameter('include_pipe_gap', True)
        self.declare_parameter('ground_truth_path', '')

        self._world_mode = str(self.get_parameter('world_mode').value).lower()
        if self._world_mode == 'submerged_pier':
            default_sx, default_sy = 0.95, 0.0
        else:
            default_sx, default_sy = -17.0, -9.0

        self._spawn_x = float(self.get_parameter('spawn_x').value)
        self._spawn_y = float(self.get_parameter('spawn_y').value)
        if self._world_mode == 'submerged_pier' and self._spawn_x == -17.0 and self._spawn_y == -9.0:
            self._spawn_x, self._spawn_y = default_sx, default_sy

        self._standoff = float(self.get_parameter('standoff_distance').value)
        self._leg_radius = float(self.get_parameter('leg_radius').value)
        self._station_keep_duration = float(self.get_parameter('station_keep_duration').value)
        self._inspect_radius = float(self.get_parameter('inspect_radius').value)
        self._wp_tol = float(self.get_parameter('waypoint_tolerance').value)
        self._wp_dwell = float(self.get_parameter('waypoint_dwell_sec').value)
        self._defect_conf_thresh = float(self.get_parameter('defect_confidence_threshold').value)
        self._defect_cooldown = float(self.get_parameter('defect_cooldown_sec').value)
        self._loop_mission = bool(self.get_parameter('loop_mission').value)
        self._include_pipe_gap = bool(self.get_parameter('include_pipe_gap').value)
        gt_path = str(self.get_parameter('ground_truth_path').value).strip()

        self._waypoints: List[Waypoint] = self._build_waypoints(gt_path)
        self._wp_idx: int = 0
        self._state: int = MissionState.TRANSIT
        self._robot_pos: Optional[Tuple[float, float, float]] = None
        self._robot_yaw: float = 0.0

        self._locked_target: Optional[Waypoint] = None
        self._station_keep_start_sec: Optional[float] = None
        self._dwell_start_sec: Optional[float] = None
        self._last_defect_trigger_sec: float = -1e9
        self._detected_defects_odom: List[Tuple[str, float, float, float]] = []

        # Subscribers
        self.create_subscription(Odometry, '/odom/filtered', self._odom_cb, 10)
        self.create_subscription(DefectDetection, '/inspect_surface', self._defect_cb, 10)

        # Publishers
        self._target_pub = self.create_publisher(PoseStamped, '/target_pose', 10)
        self._fsm_pub = self.create_publisher(MissionState, '/fsm/state', 10)
        self._marker_pub = self.create_publisher(MarkerArray, '/mission/markers', 10)

        # Timers
        self.create_timer(0.1, self._target_timer_cb)   # 10 Hz
        self.create_timer(0.2, self._fsm_timer_cb)      # 5 Hz
        self.create_timer(0.5, self._marker_timer_cb)   # 2 Hz

        self.get_logger().info(
            f'mission_planner_node ready | world={self._world_mode} | '
            f'spawn=({self._spawn_x:.2f}, {self._spawn_y:.2f}) | '
            f'waypoints={len(self._waypoints)} | station_keep={self._station_keep_duration:.1f}s'
        )

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _world_to_odom(self, wx: float, wy: float, wz: float) -> Tuple[float, float, float]:
        return (wx - self._spawn_x, wy - self._spawn_y, wz)

    def _build_waypoints(self, gt_path: str) -> List[Waypoint]:
        if self._world_mode == 'submerged_pier':
            waypoints: List[Waypoint] = []
            pier_x, pier_y, pier_z = 3.0, 0.0, -3.65
            radius = 0.55 + self._standoff
            for i in range(9):
                angle = pi + (2.0 * pi * i / 8.0)
                wx = pier_x + radius * cos(angle)
                wy = pier_y + radius * sin(angle)
                wz = pier_z + 0.5 * sin(angle)
                yaw = atan2(pier_y - wy, pier_x - wx)
                ox, oy, oz = self._world_to_odom(wx, wy, wz)
                waypoints.append(Waypoint(f'pier_wp_{i}', ox, oy, oz, yaw))
            return waypoints

        # Oil rig mode: load ground truth defects if available, else use built-in list
        defects_by_id = {d[0]: d for d in DEFAULT_OIL_RIG_DEFECTS_WORLD}
        if gt_path and Path(gt_path).is_file():
            try:
                data = json.loads(Path(gt_path).read_text(encoding='utf-8'))
                for item in data.get('defects', []):
                    pos = item.get('position_m', [])
                    if len(pos) == 3:
                        defects_by_id[str(item['id'])] = (
                            str(item['id']),
                            float(pos[0]),
                            float(pos[1]),
                            float(pos[2]),
                        )
            except Exception as exc:  # noqa: BLE001
                self.get_logger().warn(f'Failed to load ground_truth_path {gt_path}: {exc}')

        tour_order = [d[0] for d in DEFAULT_OIL_RIG_DEFECTS_WORLD]
        waypoints = []
        offset_dist = self._standoff + self._leg_radius
        for idx, defect_id in enumerate(tour_order):
            label, dx, dy, dz = defects_by_id[defect_id]
            # Approach from outward X side of each battered leg and face inward toward the leg
            side_sign = -1.0 if dx < 0.0 else 1.0
            wx = dx + side_sign * offset_dist
            wy = dy
            wz = dz
            yaw = 0.0 if side_sign < 0.0 else pi
            ox, oy, oz = self._world_to_odom(wx, wy, wz)
            waypoints.append(Waypoint(label, ox, oy, oz, yaw))

            # Insert tight conductor pipe bay traversal between west and east legs
            if self._include_pipe_gap and idx == 6:
                for pg_label, pg_x, pg_y, pg_z, pg_yaw in DEFAULT_PIPE_GAP_WORLD:
                    pox, poy, poz = self._world_to_odom(pg_x, pg_y, pg_z)
                    waypoints.append(Waypoint(pg_label, pox, poy, poz, pg_yaw))

        return waypoints

    def _active_target(self) -> Waypoint:
        if self._state == MissionState.STATION_KEEP and self._locked_target is not None:
            return self._locked_target
        return self._waypoints[self._wp_idx]

    def _odom_cb(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self._robot_pos = (float(p.x), float(p.y), float(p.z))
        self._robot_yaw = atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )
        self._step_fsm()

    def _defect_cb(self, msg: DefectDetection) -> None:
        defect_type = str(msg.defect_type).strip().lower()
        if defect_type in ('', 'none') or float(msg.confidence) < self._defect_conf_thresh:
            return

        now = self._now_sec()
        if self._state == MissionState.STATION_KEEP:
            return
        if (now - self._last_defect_trigger_sec) < self._defect_cooldown:
            return
        if self._robot_pos is None:
            return

        # Lock current pose for 5-second station-keeping inspection
        rx, ry, rz = self._robot_pos
        self._locked_target = Waypoint(
            label=f'defect_{defect_type}',
            x=rx,
            y=ry,
            z=rz,
            yaw=self._robot_yaw,
        )
        self._state = MissionState.STATION_KEEP
        self._station_keep_start_sec = now
        self._last_defect_trigger_sec = now
        self._dwell_start_sec = None

        # Record defect marker in odom frame
        dp = msg.position
        if abs(dp.x) > 1e-4 or abs(dp.y) > 1e-4 or abs(dp.z) > 1e-4:
            self._detected_defects_odom.append((defect_type, float(dp.x), float(dp.y), float(dp.z)))
        else:
            self._detected_defects_odom.append((defect_type, rx, ry, rz))

        self.get_logger().info(
            f'[FSM] Defect "{defect_type}" (conf={msg.confidence:.2f}) -> '
            f'STATION_KEEP for {self._station_keep_duration:.1f}s at ({rx:.2f}, {ry:.2f}, {rz:.2f})'
        )

    def _advance_waypoint(self) -> None:
        if self._wp_idx + 1 < len(self._waypoints):
            self._wp_idx += 1
        elif self._loop_mission:
            self._wp_idx = 0
        self._state = MissionState.TRANSIT
        self._locked_target = None
        self._station_keep_start_sec = None
        self._dwell_start_sec = None
        wp = self._waypoints[self._wp_idx]
        self.get_logger().info(
            f'[FSM] Advancing to waypoint {self._wp_idx + 1}/{len(self._waypoints)} '
            f'({wp.label}) at odom=({wp.x:.2f}, {wp.y:.2f}, {wp.z:.2f})'
        )

    def _step_fsm(self) -> None:
        if self._robot_pos is None or not self._waypoints:
            return

        now = self._now_sec()
        if self._state == MissionState.STATION_KEEP:
            if (
                self._station_keep_start_sec is not None
                and (now - self._station_keep_start_sec) >= self._station_keep_duration
            ):
                self.get_logger().info('[FSM] STATION_KEEP 5s complete -> TRANSIT')
                self._advance_waypoint()
            return

        wp = self._waypoints[self._wp_idx]
        rx, ry, rz = self._robot_pos
        dist = hypot(hypot(wp.x - rx, wp.y - ry), wp.z - rz)

        if self._state == MissionState.TRANSIT and dist <= self._inspect_radius:
            self._state = MissionState.INSPECT_SCAN
            self._dwell_start_sec = None
            self.get_logger().info(
                f'[FSM] Entered INSPECT_SCAN near {wp.label} (dist={dist:.2f} m)'
            )

        if self._state == MissionState.INSPECT_SCAN:
            if dist <= self._wp_tol:
                if self._dwell_start_sec is None:
                    self._dwell_start_sec = now
                elif (now - self._dwell_start_sec) >= self._wp_dwell:
                    self._advance_waypoint()
            else:
                self._dwell_start_sec = None

    def _target_timer_cb(self) -> None:
        wp = self._active_target()
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'odom'
        msg.pose.position.x = wp.x
        msg.pose.position.y = wp.y
        msg.pose.position.z = wp.z
        qx, qy, qz, qw = _yaw_to_quat(wp.yaw)
        msg.pose.orientation.x = qx
        msg.pose.orientation.y = qy
        msg.pose.orientation.z = qz
        msg.pose.orientation.w = qw
        self._target_pub.publish(msg)

    def _fsm_timer_cb(self) -> None:
        names = {
            MissionState.TRANSIT: 'TRANSIT',
            MissionState.INSPECT_SCAN: 'INSPECT_SCAN',
            MissionState.STATION_KEEP: 'STATION_KEEP',
        }
        msg = MissionState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'odom'
        msg.state = self._state
        msg.state_name = names.get(self._state, 'UNKNOWN')
        msg.current_waypoint_index = int(self._wp_idx)
        msg.total_waypoints = int(len(self._waypoints))
        self._fsm_pub.publish(msg)

    def _marker_timer_cb(self) -> None:
        now_msg = self.get_clock().now().to_msg()
        arr = MarkerArray()

        # 1. Planned 3D inspection path (LINE_STRIP)
        path_marker = Marker()
        path_marker.header.stamp = now_msg
        path_marker.header.frame_id = 'odom'
        path_marker.ns = 'inspection_path'
        path_marker.id = 0
        path_marker.type = Marker.LINE_STRIP
        path_marker.action = Marker.ADD
        path_marker.scale.x = 0.08
        path_marker.color.r = 0.2
        path_marker.color.g = 0.8
        path_marker.color.b = 1.0
        path_marker.color.a = 0.8
        for wp in self._waypoints:
            path_marker.points.append(Point(x=wp.x, y=wp.y, z=wp.z))
        arr.markers.append(path_marker)

        # 2. Active target highlight sphere
        active = self._active_target()
        tgt_marker = Marker()
        tgt_marker.header.stamp = now_msg
        tgt_marker.header.frame_id = 'odom'
        tgt_marker.ns = 'active_target'
        tgt_marker.id = 1
        tgt_marker.type = Marker.SPHERE
        tgt_marker.action = Marker.ADD
        tgt_marker.pose.position.x = active.x
        tgt_marker.pose.position.y = active.y
        tgt_marker.pose.position.z = active.z
        tgt_marker.pose.orientation.w = 1.0
        tgt_marker.scale.x = 0.45
        tgt_marker.scale.y = 0.45
        tgt_marker.scale.z = 0.45
        if self._state == MissionState.STATION_KEEP:
            tgt_marker.color.r, tgt_marker.color.g, tgt_marker.color.b = 1.0, 0.2, 0.2
        elif self._state == MissionState.INSPECT_SCAN:
            tgt_marker.color.r, tgt_marker.color.g, tgt_marker.color.b = 1.0, 0.85, 0.1
        else:
            tgt_marker.color.r, tgt_marker.color.g, tgt_marker.color.b = 0.1, 1.0, 0.3
        tgt_marker.color.a = 0.9
        arr.markers.append(tgt_marker)

        # 3. Detected defects (red cubes)
        for i, (_, dx, dy, dz) in enumerate(self._detected_defects_odom):
            m = Marker()
            m.header.stamp = now_msg
            m.header.frame_id = 'odom'
            m.ns = 'detected_defects'
            m.id = 100 + i
            m.type = Marker.CUBE
            m.action = Marker.ADD
            m.pose.position.x = dx
            m.pose.position.y = dy
            m.pose.position.z = dz
            m.pose.orientation.w = 1.0
            m.scale.x = 0.35
            m.scale.y = 0.35
            m.scale.z = 0.35
            m.color.r = 1.0
            m.color.g = 0.15
            m.color.b = 0.15
            m.color.a = 0.95
            arr.markers.append(m)

        self._marker_pub.publish(arr)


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
