#!/usr/bin/env python3
"""Animate the translucent Java Sea wave strips in Gazebo using Trochoid wave physics.

Evaluates OffshoreWaveOrbitalModel.elevation(x, 0, t) and surface_gradient(x, 0, t)
synchronized with the active Java Sea preset, updating wave_strip_0..8 poses via
/world/submerged_pier_inspection/set_pose so surface waves visibly undulate in Gazebo GUI.
"""

from __future__ import annotations

import math

import rclpy
from rclpy.node import Node
from ros_gz_interfaces.srv import SetEntityPose

from dave_offshore_current import DaveOffshoreCurrentModel


STRIP_X_POSITIONS = (-6.00, -3.75, -1.50, 0.75, 3.00, 5.25, 7.50, 9.75, 12.00)


def _rpy_to_quat(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


class WaveSurfaceAnimatorNode(Node):
    def __init__(self) -> None:
        super().__init__('wave_surface_animator')
        self.declare_parameter('world_name', 'submerged_pier_inspection')
        self.declare_parameter('java_sea_preset', 'java_sea_west_monsoon')
        self.declare_parameter('update_rate_hz', 15.0)
        self.declare_parameter('seed', 42)
        self.declare_parameter('orbit_robot', True)
        self.declare_parameter('orbit_radius_m', 2.05)
        self.declare_parameter('orbit_speed_rad_s', 0.25)
        self.declare_parameter('animate_coast_waves', False)
        self.declare_parameter('site_mode', 'submerged_pier')

        world_name = str(self.get_parameter('world_name').value)
        preset = str(self.get_parameter('java_sea_preset').value)
        rate_hz = max(float(self.get_parameter('update_rate_hz').value), 1.0)
        seed = int(self.get_parameter('seed').value)
        self.orbit_robot = bool(self.get_parameter('orbit_robot').value)
        self.orbit_radius = float(self.get_parameter('orbit_radius_m').value)
        self.orbit_speed = float(self.get_parameter('orbit_speed_rad_s').value)
        self.animate_coast_waves = bool(self.get_parameter('animate_coast_waves').value)
        self.site_mode = str(self.get_parameter('site_mode').value)

        self.model = DaveOffshoreCurrentModel(java_sea_preset=preset, seed=seed)
        self.pose_client = self.create_client(
            SetEntityPose, f'/world/{world_name}/set_pose'
        )
        self._start_ns: int | None = None
        self._last_tick_s: float | None = None
        if self.site_mode == 'oil_rig':
            self._wave_ref_xy = (-15.0, -9.0)
            self._flow_bounds_x = (-24.0, 18.0)
            self._flow_bounds_y = (-20.0, 20.0)
            self._flow_layers = [
                [-16.0, -9.0, -3.0],
                [-14.0, -7.5, -6.0],
                [-10.0, -10.5, -9.5],
                [-18.0, -6.0, -13.0],
            ]
            self._flow_base_z = (-3.0, -6.0, -9.5, -13.0)
        else:
            self._wave_ref_xy = (3.0, 0.0)
            self._flow_bounds_x = (-4.0, 7.0)
            self._flow_bounds_y = (-4.0, 4.0)
            self._flow_layers = [
                [-2.0, 0.0, -1.4],
                [1.5, 0.0, -3.2],
                [4.2, 0.0, -4.8],
                [0.0, 0.0, -6.4],
            ]
            self._flow_base_z = (-1.4, -3.2, -4.8, -6.4)
        self.create_timer(1.0 / rate_hz, self._on_tick)
        self.get_logger().info(
            f'wave_surface_animator ready (site_mode={self.site_mode}, preset={preset}, rate={rate_hz:.1f} Hz)'
        )

    def _on_tick(self) -> None:
        if not self.pose_client.service_is_ready():
            return

        now_ns = self.get_clock().now().nanoseconds
        if self._start_ns is None:
            self._start_ns = now_ns
        t_sim = max(0.0, (now_ns - self._start_ns) / 1e9)
        dt = 0.0 if self._last_tick_s is None else max(0.0, min(0.2, t_sim - self._last_tick_s))
        self._last_tick_s = t_sim

        if self.animate_coast_waves:
            ref_x, ref_y = self._wave_ref_xy
            eta = self.model.waves.elevation(ref_x, ref_y, t_sim)
            detadx, detady = self.model.waves.surface_gradient(ref_x, ref_y, t_sim)
            # Clear surface undulation + travelling wave ripple across the water mesh
            pitch = -0.85 * math.atan(detadx)
            roll = 0.85 * math.atan(detady)
            qx, qy, qz, qw = _rpy_to_quat(roll, pitch, 0.0)

            req = SetEntityPose.Request()
            req.entity.name = 'coast_waves'
            req.entity.type = 2  # MODEL
            req.pose.position.x = float(2.5 * math.sin(0.45 * t_sim))
            req.pose.position.y = float(1.6 * math.cos(0.35 * t_sim))
            req.pose.position.z = float(eta)
            req.pose.orientation.x = qx
            req.pose.orientation.y = qy
            req.pose.orientation.z = qz
            req.pose.orientation.w = qw
            self.pose_client.call_async(req)

            # Animate underwater water-parcel layers with real 3D orbital + current flow
            x_min, x_max = self._flow_bounds_x
            y_min, y_max = self._flow_bounds_y
            for idx, (layer, z0) in enumerate(zip(self._flow_layers, self._flow_base_z)):
                vx, vy, vz = self.model.vector(t_sim, depth_z_enu=layer[2], x=layer[0], y=layer[1])
                layer[0] += vx * dt
                layer[1] += vy * dt
                layer[2] = min(z0 + 0.45, max(z0 - 0.45, layer[2] + vz * dt))
                if layer[0] > x_max:
                    layer[0] = x_min
                elif layer[0] < x_min:
                    layer[0] = x_max
                if layer[1] > y_max:
                    layer[1] = y_min
                elif layer[1] < y_min:
                    layer[1] = y_max

                p_req = SetEntityPose.Request()
                p_req.entity.name = f'water_flow_{idx}'
                p_req.entity.type = 2
                p_req.pose.position.x = float(layer[0])
                p_req.pose.position.y = float(layer[1])
                p_req.pose.position.z = float(layer[2])
                p_req.pose.orientation.w = 1.0
                self.pose_client.call_async(p_req)
        else:
            for idx, x_pos in enumerate(STRIP_X_POSITIONS):
                eta = self.model.waves.elevation(x_pos, 0.0, t_sim)
                detadx, detady = self.model.waves.surface_gradient(x_pos, 0.0, t_sim)
                # In ENU, positive pitch tilts +X downward -> pitch = -atan(d_eta/dx)
                pitch = -math.atan(detadx)
                roll = math.atan(detady)
                qx, qy, qz, qw = _rpy_to_quat(roll, pitch, 0.0)

                req = SetEntityPose.Request()
                req.entity.name = f'wave_strip_{idx}'
                req.entity.type = 2  # MODEL
                req.pose.position.x = float(x_pos)
                req.pose.position.y = 0.0
                req.pose.position.z = float(eta)
                req.pose.orientation.x = qx
                req.pose.orientation.y = qy
                req.pose.orientation.z = qz
                req.pose.orientation.w = qw
                self.pose_client.call_async(req)

        if self.orbit_robot:
            # Orbit around pier center (3.0, 0.0, -4.2) while keeping front camera (+X) facing the shaft
            angle = math.pi + self.orbit_speed * t_sim
            rx = 3.0 + self.orbit_radius * math.cos(angle)
            ry = 0.0 + self.orbit_radius * math.sin(angle)
            rz = -4.2 + 1.0 * math.sin(0.35 * t_sim)
            yaw = math.atan2(-math.sin(angle), -math.cos(angle))
            rqx, rqy, rqz, rqw = _rpy_to_quat(0.0, 0.0, yaw)

            r_req = SetEntityPose.Request()
            r_req.entity.name = 'bluerov2_camera_preview_pod'
            r_req.entity.type = 2
            r_req.pose.position.x = float(rx)
            r_req.pose.position.y = float(ry)
            r_req.pose.position.z = float(rz)
            r_req.pose.orientation.x = rqx
            r_req.pose.orientation.y = rqy
            r_req.pose.orientation.z = rqz
            r_req.pose.orientation.w = rqw
            self.pose_client.call_async(r_req)


def main() -> None:
    rclpy.init()
    node = WaveSurfaceAnimatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
