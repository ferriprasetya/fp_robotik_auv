"""Adapt Gazebo sensor messages for the robot_localization EKF."""
import math
from pathlib import Path

import rclpy
import yaml
from geometry_msgs.msg import PoseWithCovarianceStamped, TwistWithCovarianceStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import FluidPressure

class EkfFusionNode(Node):
    def __init__(self):
        super().__init__('ekf_fusion_node')
        contract_path = self.declare_parameter('contract_path', '').value
        environment = yaml.safe_load(Path(contract_path).read_text())['environment']
        self.pressure_gradient = environment['fluid_density'] * environment['gravity']
        self.surface_pressure = self.declare_parameter('surface_pressure', 101325.0).value
        self.depth_offset = self.declare_parameter('depth_z_offset', 0.067992).value
        self.dvl_pub = self.create_publisher(TwistWithCovarianceStamped, 'lowlevel/dvl', 10)
        self.depth_pub = self.create_publisher(PoseWithCovarianceStamped, 'lowlevel/depth', 10)
        self.create_subscription(TwistWithCovarianceStamped, '/dvl/vel', self.publish_dvl,
                                 qos_profile_sensor_data)
        depth_type = self.declare_parameter('depth_type', 'pressure').value
        if depth_type == 'pressure':
            self.create_subscription(FluidPressure, '/depth', self.publish_pressure,
                                     qos_profile_sensor_data)
        elif depth_type == 'pose':
            self.create_subscription(PoseWithCovarianceStamped, '/depth', self.publish_depth_pose,
                                     qos_profile_sensor_data)
        else:
            raise ValueError('depth_type must be pressure or pose')

    def stamp(self, header):
        if not (header.stamp.sec or header.stamp.nanosec):
            header.stamp = self.get_clock().now().to_msg()
        return header.stamp.sec * 10**9 + header.stamp.nanosec

    def publish_dvl(self, msg):
        linear = msg.twist.twist.linear
        if msg.header.frame_id not in ('', 'dvl_link', 'base_link'):
            return
        if not all(math.isfinite(v) for v in (linear.x, linear.y, linear.z)) or not self.stamp(msg.header):
            return
        # A1's plugin measures velocity of base_link, regardless of the label used by the bridge.
        msg.header.frame_id = 'base_link'
        covariance = list(msg.twist.covariance)
        for index in (0, 7, 14):
            if not math.isfinite(covariance[index]) or covariance[index] <= 0:
                covariance[index] = 0.002**2
        if not all(math.isfinite(v) for v in covariance):
            return
        msg.twist.covariance = covariance
        self.dvl_pub.publish(msg)

    def publish_pressure(self, msg):
        stamp_ns = self.stamp(msg.header)
        if not stamp_ns or not math.isfinite(msg.fluid_pressure) or msg.fluid_pressure <= 0.0:
            return
        if msg.header.frame_id not in ('', 'depth_link', 'base_link'):
            return
        variance = msg.variance if math.isfinite(msg.variance) and msg.variance > 0 else 50.0**2
        gauge_pressure = msg.fluid_pressure - self.surface_pressure
        # Near the surface the A1 plugin clamps depth to zero. Do not fuse a
        # near-surface pressure sample as a precise position measurement.
        if gauge_pressure <= 3.0 * math.sqrt(variance):
            return
        sensor_z = -gauge_pressure / self.pressure_gradient
        if msg.header.frame_id != 'base_link':
            sensor_z -= self.depth_offset
        pose = PoseWithCovarianceStamped()
        pose.header.stamp = msg.header.stamp
        pose.header.frame_id = 'odom'
        pose.pose.pose.position.z = sensor_z
        pose.pose.pose.orientation.w = 1.0
        pose.pose.covariance[14] = variance / self.pressure_gradient**2
        self.depth_pub.publish(pose)

    def publish_depth_pose(self, msg):
        # Pose mode expects base_link Z relative to the same ENU origin as odom.
        if msg.header.frame_id != 'odom' or not self.stamp(msg.header):
            return
        if not math.isfinite(msg.pose.pose.position.z):
            return
        variance = msg.pose.covariance[14]
        if not math.isfinite(variance) or variance <= 0:
            msg.pose.covariance[14] = (50.0 / self.pressure_gradient)**2
        self.depth_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = EkfFusionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
