"""Mock Sensor Publisher for Independent Node Testing (Tanpa Gazebo).

Mem-publish data dummy sesuai contracts/topics_contract.md agar Anggota 3, 4, 7, dan 8
bisa mengetes node masing-masing secara independen sebelum Gazebo (Anggota 1 & 2) selesai.

Topics published:
  - /imu/data (sensor_msgs/Imu)
  - /dvl/vel (geometry_msgs/TwistWithCovarianceStamped)
  - /depth (sensor_msgs/FluidPressure)
  - /odom/filtered (nav_msgs/Odometry)
  - /cam/rgb (sensor_msgs/Image, 640x480 dummy rgb8)
  - /sonar (sensor_msgs/PointCloud2, empty valid cloud)
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistWithCovarianceStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import FluidPressure, Image, Imu, PointCloud2


class MockSensorsNode(Node):
    def __init__(self) -> None:
        super().__init__('mock_sensors_node')
        self.imu_pub = self.create_publisher(Imu, '/imu/data', 10)
        self.dvl_pub = self.create_publisher(TwistWithCovarianceStamped, '/dvl/vel', 10)
        self.depth_pub = self.create_publisher(FluidPressure, '/depth', 10)
        self.odom_pub = self.create_publisher(Odometry, '/odom/filtered', 10)
        self.cam_pub = self.create_publisher(Image, '/cam/rgb', 10)
        self.sonar_pub = self.create_publisher(PointCloud2, '/sonar', 10)

        self.create_timer(0.1, self._publish_dummy)  # 10 Hz lightweight mock
        self.get_logger().info('mock_sensors_node running (10 Hz dummy streams)')

    def _publish_dummy(self) -> None:
        now = self.get_clock().now().to_msg()

        imu = Imu()
        imu.header.stamp = now
        imu.header.frame_id = 'base_link'
        imu.orientation.w = 1.0
        self.imu_pub.publish(imu)

        dvl = TwistWithCovarianceStamped()
        dvl.header.stamp = now
        dvl.header.frame_id = 'base_link'
        self.dvl_pub.publish(dvl)

        depth = FluidPressure()
        depth.header.stamp = now
        depth.header.frame_id = 'base_link'
        depth.fluid_pressure = 121325.0  # ~2m depth in seawater
        self.depth_pub.publish(depth)

        odom = Odometry()
        odom.header.stamp = now
        odom.header.frame_id = 'odom'
        odom.child_frame_id = 'base_link'
        odom.pose.pose.position.z = -2.0
        odom.pose.pose.orientation.w = 1.0
        self.odom_pub.publish(odom)

        cam = Image()
        cam.header.stamp = now
        cam.header.frame_id = 'camera_link'
        cam.height = 480
        cam.width = 640
        cam.encoding = 'rgb8'
        cam.step = 640 * 3
        cam.data = bytes(cam.height * cam.step)
        self.cam_pub.publish(cam)

        sonar = PointCloud2()
        sonar.header.stamp = now
        sonar.header.frame_id = 'sonar_link'
        self.sonar_pub.publish(sonar)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MockSensorsNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

