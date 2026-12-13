#!/usr/bin/env python3
"""ROS 2 Dynamic Marine Life Manager Node for Gazebo Sim (auv_gazebo).

Manages randomized spawning, smooth 3D swimming trajectories, natural despawn,
and object pooling of low-poly Quaternius marine life obstacles via Gazebo's
UserCommands services (/world/<world>/create, /set_pose, /remove).

Uses simulation time (/clock) and subscribes to /odom/filtered strictly for
collision-safe spawn/despawn distance checks. Ground-truth fish positions are
published only on /marine_life/status and /marine_life/markers for RViz2 and
evaluation — never consumed by RL or PID controllers.
"""

from __future__ import annotations

import json
import os
from typing import Optional

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Pose
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from ros_gz_interfaces.srv import DeleteEntity, SetEntityPose, SpawnEntity
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

from marine_life_engine import (
    FishEntity,
    MarineLifeEngine,
    load_marine_life_config,
    rpy_to_quat,
)


def _entity_pose_msg(entity: FishEntity) -> Pose:
    pose = Pose()
    pose.position.x = float(entity.position[0])
    pose.position.y = float(entity.position[1])
    pose.position.z = float(entity.position[2])
    qx, qy, qz, qw = rpy_to_quat(*entity.rpy)
    pose.orientation.x = qx
    pose.orientation.y = qy
    pose.orientation.z = qz
    pose.orientation.w = qw
    return pose


class MarineLifeManagerNode(Node):
    def __init__(self) -> None:
        super().__init__("marine_life_manager")

        try:
            default_cfg_path = os.path.join(
                get_package_share_directory("auv_gazebo"), "config", "marine_life.yaml"
            )
        except Exception:
            default_cfg_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "config",
                "marine_life.yaml",
            )
        self.declare_parameter("config_file", default_cfg_path)
        self.declare_parameter("preset", "standard")
        self.declare_parameter("site_mode", "submerged_pier")
        self.declare_parameter("enabled", True)
        self.declare_parameter("random_seed", -1)
        self.declare_parameter("enable_collision", True)
        self.declare_parameter("enable_swimming_animation", True)
        self.declare_parameter("robot_init_x", 0.95)
        self.declare_parameter("robot_init_y", 0.0)
        self.declare_parameter("robot_init_z", -3.65)

        cfg_path = str(self.get_parameter("config_file").value)
        preset = str(self.get_parameter("preset").value)
        site_mode = str(self.get_parameter("site_mode").value)
        enabled = bool(self.get_parameter("enabled").value)
        seed_param = int(self.get_parameter("random_seed").value)
        enable_collision = bool(self.get_parameter("enable_collision").value)
        enable_anim = bool(self.get_parameter("enable_swimming_animation").value)

        overrides = {
            "enabled": enabled,
            "site_mode": site_mode,
            "enable_collision": enable_collision,
            "enable_swimming_animation": enable_anim,
        }
        if seed_param >= 0:
            overrides["random_seed"] = seed_param

        models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(cfg_path))), "models")
        self.cfg = load_marine_life_config(cfg_path, preset=preset, overrides=overrides)
        self.engine = MarineLifeEngine(self.cfg, models_dir=models_dir)

        self._robot_pos = [
            float(self.get_parameter("robot_init_x").value),
            float(self.get_parameter("robot_init_y").value),
            float(self.get_parameter("robot_init_z").value),
        ]

        world = self.cfg.world_name
        self.spawn_client = self.create_client(SpawnEntity, f"/world/{world}/create")
        self.pose_client = self.create_client(SetEntityPose, f"/world/{world}/set_pose")
        self.delete_client = self.create_client(DeleteEntity, f"/world/{world}/remove")

        self.create_subscription(Odometry, "/odom/filtered", self._on_odom, 10)
        self.status_pub = self.create_publisher(String, "/marine_life/status", 10)
        self.marker_pub = self.create_publisher(MarkerArray, "/marine_life/markers", 10)

        self._last_sim_ns: Optional[int] = None
        self._start_sim_ns: Optional[int] = None
        self._last_status_time: float = -10.0

        rate_hz = max(1.0, float(self.cfg.update_rate_hz))
        self.create_timer(1.0 / rate_hz, self._on_tick)
        self.get_logger().info(
            f"marine_life_manager initialized (enabled={self.cfg.enabled}, "
            f"preset={preset}, seed={self.cfg.random_seed}, "
            f"max_active={self.cfg.max_active_entities}, pooling={self.cfg.use_object_pooling})"
        )

    def _on_odom(self, msg: Odometry) -> None:
        self._robot_pos = [
            float(msg.pose.pose.position.x),
            float(msg.pose.pose.position.y),
            float(msg.pose.pose.position.z),
        ]

    def _send_spawn(self, entity: FishEntity, sdf_xml: str) -> None:
        req = SpawnEntity.Request()
        req.entity_factory.name = entity.entity_name
        req.entity_factory.allow_renaming = False
        req.entity_factory.sdf = sdf_xml
        req.entity_factory.pose = _entity_pose_msg(entity)
        req.entity_factory.relative_to = "world"
        future = self.spawn_client.call_async(req)

        def _done(fut) -> None:
            try:
                res = fut.result()
                if res is not None and res.success:
                    entity.spawned_in_sim = True
            except Exception as exc:
                self.get_logger().warning(f"Spawn failed for {entity.entity_name}: {exc}")

        future.add_done_callback(_done)

    def _send_pose(self, entity: FishEntity) -> None:
        if not entity.spawned_in_sim:
            return
        req = SetEntityPose.Request()
        req.entity.name = entity.entity_name
        req.entity.type = 2  # MODEL
        req.pose = _entity_pose_msg(entity)
        self.pose_client.call_async(req)

    def _send_remove(self, entity_name: str) -> None:
        if not self.delete_client.service_is_ready():
            return
        req = DeleteEntity.Request()
        req.entity.name = entity_name
        req.entity.type = 2  # MODEL
        self.delete_client.call_async(req)

    def _publish_debug(self, sim_time: float) -> None:
        if sim_time - self._last_status_time < 1.0:
            return
        self._last_status_time = sim_time
        summary = self.engine.summary()
        summary["sim_time"] = round(sim_time, 2)
        summary["entities"] = [
            {
                "name": e.entity_name,
                "species": e.species,
                "mode": e.swim_mode,
                "pos": [round(float(v), 3) for v in e.position],
                "speed": round(e.current_speed_mps or e.speed_mps, 3),
            }
            for e in self.engine.active_entities
        ]
        msg = String()
        msg.data = json.dumps(summary)
        self.status_pub.publish(msg)

        markers = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        for idx, e in enumerate(self.engine.active_entities):
            m = Marker()
            m.header.frame_id = "world"
            m.header.stamp = stamp
            m.ns = "marine_life"
            m.id = idx
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose = _entity_pose_msg(e)
            spec = self.cfg.species[e.species]
            m.scale.x = float(spec.base_dims[0] * e.scale)
            m.scale.y = float(spec.base_dims[1] * e.scale)
            m.scale.z = float(spec.base_dims[2] * e.scale)
            m.color.r = 0.2
            m.color.g = 0.8
            m.color.b = 0.9
            m.color.a = 0.55
            markers.markers.append(m)
        self.marker_pub.publish(markers)

    def _on_tick(self) -> None:
        if not self.cfg.enabled:
            return
        if not (self.spawn_client.service_is_ready() and self.pose_client.service_is_ready()):
            return

        now_ns = self.get_clock().now().nanoseconds
        if now_ns == 0:
            return  # Wait for /clock when use_sim_time=True

        if self._start_sim_ns is None:
            self._start_sim_ns = now_ns
            self._last_sim_ns = now_ns

        dt = max(0.0, (now_ns - (self._last_sim_ns or now_ns)) / 1e9)
        if dt == 0.0 and self.engine._initialized:
            return  # Simulation paused
        self._last_sim_ns = now_ns
        sim_time = max(0.0, (now_ns - self._start_sim_ns) / 1e9)

        actions = self.engine.step(sim_time, dt, self._robot_pos)
        for entity, sdf_xml in actions.to_spawn:
            self._send_spawn(entity, sdf_xml)
        for entity in actions.to_update:
            self._send_pose(entity)
        for entity in actions.to_park:
            self._send_pose(entity)
        for name in actions.to_remove:
            self._send_remove(name)

        self._publish_debug(sim_time)


def main() -> None:
    rclpy.init()
    node = MarineLifeManagerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
