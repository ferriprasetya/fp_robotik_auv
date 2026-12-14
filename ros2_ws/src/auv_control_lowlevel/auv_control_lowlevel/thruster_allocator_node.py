"""Publish per-thruster Newton commands for BlueROV2 Heavy."""
from pathlib import Path

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import WrenchStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Float64, Float64MultiArray

from .allocation import allocate, body_up, build_matrix


class ThrusterAllocatorNode(Node):
    def __init__(self):
        super().__init__('thruster_allocator_node')
        path = self.declare_parameter('contract_path', '').value
        contract = yaml.safe_load(Path(path).read_text())
        self.period = float(contract['environment']['control_dt'])
        self.limit = float(contract['actuation']['max_thrust_per_thruster'])
        if not np.isfinite([self.period, self.limit]).all() or min(self.period, self.limit) <= 0:
            raise ValueError('control_dt and max_thrust_per_thruster must be positive')
        self.matrix = build_matrix(contract['actuation'])
        self.pseudoinverse = np.linalg.pinv(self.matrix)
        self.timeout = self.declare_parameter('command_timeout', 0.25).value
        self.odom_timeout = self.declare_parameter('odom_timeout', 0.25).value
        self.stabilize = self.declare_parameter('stabilize_roll_pitch', True).value
        self.kp = np.array(self.declare_parameter('attitude_kp', [31.0, 31.0]).value)
        self.kd = np.array(self.declare_parameter('attitude_kd', [5.8, 5.8]).value)
        self.max_correction = self.declare_parameter('max_attitude_torque', 25.0).value
        self.command = None
        self.attitude = None
        self.last_tick = None
        self.channels = [
            self.create_publisher(Float64, f'/thrusters/cmd_{number}', 1)
            for number in range(1, 9)
        ]
        self.log_pub = self.create_publisher(Float64MultiArray, '/thrusters/pwm', 10)
        self.create_subscription(WrenchStamped, '/cmd_wrench', self.update_command, 1)
        self.create_subscription(Odometry, '/odom/filtered', self.update_attitude, 1)
        self.create_timer(self.period, self.publish_thrust)

    def update_command(self, msg):
        force, torque = msg.wrench.force, msg.wrench.torque
        wrench = np.array([force.x, force.y, force.z, torque.x, torque.y, torque.z])
        self.command = None
        if msg.header.frame_id == 'base_link' and np.isfinite(wrench).all():
            now = self.get_clock().now().nanoseconds
            stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
            self.command = (stamp or now, wrench)

    def update_attitude(self, msg):
        self.attitude = None
        if msg.child_frame_id != 'base_link':
            return
        up = body_up(msg.pose.pose.orientation)
        angular = msg.twist.twist.angular
        rate = np.array([angular.x, angular.y])
        if up is not None and np.isfinite(rate).all():
            stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
            self.attitude = (stamp or self.get_clock().now().nanoseconds, up, rate)

    def publish_thrust(self):
        now = self.get_clock().now().nanoseconds
        if self.last_tick is not None and now < self.last_tick:
            self.command = self.attitude = None
        self.last_tick = now
        thrust = np.zeros(8)
        if self.command is not None and 0 <= now - self.command[0] <= self.timeout * 1e9:
            wrench = self.command[1].copy()
            if (self.stabilize and self.attitude is not None
                    and 0 <= now - self.attitude[0] <= self.odom_timeout * 1e9):
                _, up, rate = self.attitude
                correction = self.kp * np.array([-up[1], up[0]]) - self.kd * rate
                wrench[3:5] += np.clip(correction, -self.max_correction, self.max_correction)
            try:
                thrust = allocate(self.matrix, self.pseudoinverse, wrench, self.limit)
            except (RuntimeError, ValueError) as error:
                self.get_logger().error(str(error), throttle_duration_sec=2.0)
        for publisher, value in zip(self.channels, thrust):
            publisher.publish(Float64(data=float(value)))
        self.log_pub.publish(Float64MultiArray(data=thrust.tolist()))


def main(args=None):
    rclpy.init(args=args)
    node = ThrusterAllocatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
