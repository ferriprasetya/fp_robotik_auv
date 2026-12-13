"""Produce the 40-element SAC observation from Gazebo's ROS topics."""

import numpy as np
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Float32MultiArray


def sector_distances(msg, lidar):
    points = point_cloud2.read_points_numpy(msg, field_names=('x', 'y', 'z'), skip_nans=True)
    points = points[np.isfinite(points).all(axis=1)]
    distances = np.linalg.norm(points, axis=1)
    valid = distances > 0
    points, distances = points[valid], distances[valid]
    angles = np.arctan2(points[:, 1], points[:, 0])
    if lidar:
        sectors = np.floor((angles + np.pi) * (16 / (2 * np.pi))).astype(int) % 16
        bins, lower, upper = 16, 0.15, 12.0
    else:
        elevations = np.arctan2(points[:, 2], np.hypot(points[:, 0], points[:, 1]))
        azimuth = np.clip(np.rint((angles + np.pi / 3) / (np.pi / 6)).astype(int), 0, 4)
        elevation = np.clip(np.rint((elevations + np.pi / 12) / (np.pi / 12)).astype(int), 0, 2)
        sectors = elevation * 5 + azimuth
        bins, lower, upper = 15, 0.10, 6.0
    result = np.full(bins, upper, dtype=np.float32)
    np.minimum.at(result, sectors, distances)
    return np.clip(result, lower, upper) / upper


def yaw(q):
    return np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))


def body_position(delta, q):
    vector = np.array([-q.x, -q.y, -q.z])
    return delta + 2 * np.cross(vector, np.cross(vector, delta) + q.w * delta)


class SensorProcessorNode(Node):
    def __init__(self):
        super().__init__('sensor_processor_node')
        self.target = None
        self.clouds = {}
        self.publisher = self.create_publisher(Float32MultiArray, '/rl/observation', 10)
        self.create_subscription(PoseStamped, '/target_pose', self.on_target, 10)
        self.create_subscription(Odometry, '/odom/filtered', self.on_odometry, qos_profile_sensor_data)
        self.create_subscription(PointCloud2, '/sonar', self.on_sonar, qos_profile_sensor_data)
        self.create_subscription(PointCloud2, '/lidar/points', self.on_lidar, qos_profile_sensor_data)

    def on_target(self, message):
        self.target = message

    def on_sonar(self, message):
        self.clouds['sonar'] = (self.get_clock().now(), sector_distances(message, lidar=False))

    def on_lidar(self, message):
        self.clouds['lidar'] = (self.get_clock().now(), sector_distances(message, lidar=True))

    def on_odometry(self, message):
        if self.target is None or self.target.header.frame_id != message.header.frame_id:
            return
        if len(self.clouds) != 2:
            return
        now = self.get_clock().now()
        if any(not 0 <= (now - stamp).nanoseconds <= 500_000_000 for stamp, _ in self.clouds.values()):
            return
        current = message.pose.pose
        goal = self.target.pose
        delta = np.array([goal.position.x - current.position.x,
                          goal.position.y - current.position.y,
                          goal.position.z - current.position.z])
        heading = yaw(goal.orientation) - yaw(current.orientation)
        twist = message.twist.twist
        observation = np.concatenate((
            np.clip(body_position(delta, current.orientation), -12, 12),
            [np.sin(heading), np.cos(heading), twist.linear.x, twist.linear.y,
             twist.linear.z, twist.angular.z],
            self.clouds['sonar'][1], self.clouds['lidar'][1],
        ))
        if np.isfinite(observation).all():
            self.publisher.publish(Float32MultiArray(data=observation.tolist()))


def main(args=None):
    rclpy.init(args=args)
    node = SensorProcessorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
