"""Run ONNX inference and publish a body-frame wrench."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import WrenchStamped
import numpy as np
import onnxruntime as ort
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
import yaml


class RlPolicyNode(Node):
    def __init__(self):
        super().__init__('rl_policy_node')
        model = Path(self.declare_parameter('model_path', 'inspect_policy.onnx').value).expanduser()
        if model.parent == Path('.') and not model.is_file():
            model = Path(get_package_share_directory('auv_autonomy')) / 'models' / model
        contract = Path(self.declare_parameter('contract_path', '').value)
        limits = yaml.safe_load(contract.read_text())['actuation']['wrench_limits']
        self.limits = np.array([limits[key] for key in ('fx_max', 'fy_max', 'fz_max', 'tau_psi_max')])

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model), sess_options=options, providers=['CPUExecutionProvider']
        )
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (len(inputs) != 1 or inputs[0].type != 'tensor(float)'
                or inputs[0].shape[1:] != [40] or len(outputs) != 1 or outputs[0].shape[1:] != [4]):
            raise ValueError(f'{model}: expected float observations [batch, 40] and actions [batch, 4]')
        self.input_name = inputs[0].name
        self.last_observation = None
        self.smoothing_alpha = float(
            np.clip(self.declare_parameter('wrench_smoothing_alpha', 0.35).value, 0.05, 1.0)
        )
        self.prev_wrench = np.zeros(4, dtype=np.float64)
        self.publisher = self.create_publisher(WrenchStamped, '/cmd_wrench', 10)
        self.create_subscription(Float32MultiArray, '/rl/observation', self.on_observation, 10)
        self.create_timer(0.1, self.stop_if_stale)
        self.get_logger().info(f'Loaded ONNX policy: {model}')

    def publish(self, wrench, now):
        message = WrenchStamped()
        message.header.frame_id = 'base_link'
        message.header.stamp = now.to_msg()
        message.wrench.force.x, message.wrench.force.y, message.wrench.force.z = map(float, wrench[:3])
        message.wrench.torque.z = float(wrench[3])
        self.publisher.publish(message)

    def stop_if_stale(self):
        now = self.get_clock().now()
        if self.last_observation is None or not 0 <= (
            now - self.last_observation
        ).nanoseconds <= 500_000_000:
            self.prev_wrench[:] = 0.0
            self.publish([0.0] * 4, now)

    def on_observation(self, message):
        observation = np.asarray(message.data, dtype=np.float32)
        if observation.shape != (40,) or not np.isfinite(observation).all():
            return
        action = self.session.run(None, {self.input_name: observation[None, :]})[0][0]
        if np.isfinite(action).all():
            now = self.get_clock().now()
            self.last_observation = now
            raw_wrench = np.clip(action, -1, 1) * self.limits
            self.prev_wrench = (
                self.smoothing_alpha * raw_wrench + (1.0 - self.smoothing_alpha) * self.prev_wrench
            )
            self.publish(self.prev_wrench, now)


def main(args=None):
    rclpy.init(args=args)
    node = RlPolicyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
