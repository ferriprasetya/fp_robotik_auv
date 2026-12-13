"""RL Policy Inference Node (PIC: Anggota 7).

Runs ONNX Runtime inference on models/inspect_policy.onnx (or any compatible
40-dim / 24-dim policy such as inspect_policy_nodr.onnx, inspect_policy_ppo.onnx)
to map /rl/observation -> 4-dim action in [-1, 1] -> /cmd_wrench.

Subscribes: /rl/observation (std_msgs/Float32MultiArray)
Publishes:  /cmd_wrench (geometry_msgs/WrenchStamped)
"""

from __future__ import annotations

import os
from pathlib import Path
from time import perf_counter
from typing import Optional

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from geometry_msgs.msg import WrenchStamped
import numpy as np
import onnxruntime as ort
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
import yaml


def _resolve_model_path(explicit: str) -> Path:
    if explicit:
        p = Path(explicit).expanduser()
        if p.is_file():
            return p
        # Also allow bare filename inside auv_autonomy/models/
        try:
            share_candidate = Path(get_package_share_directory('auv_autonomy')) / 'models' / explicit
            if share_candidate.is_file():
                return share_candidate
        except PackageNotFoundError:
            pass
        src_candidate = Path(__file__).resolve().parents[1] / 'models' / explicit
        if src_candidate.is_file():
            return src_candidate
        raise FileNotFoundError(f'ONNX policy model not found: {explicit}')

    candidates = []
    try:
        candidates.append(
            Path(get_package_share_directory('auv_autonomy')) / 'models' / 'inspect_policy.onnx'
        )
    except PackageNotFoundError:
        pass
    candidates.append(Path(__file__).resolve().parents[1] / 'models' / 'inspect_policy.onnx')
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError('Could not locate default inspect_policy.onnx')


def _load_wrench_limits(contract_path: str) -> tuple[float, float, float, float]:
    defaults = (80.0, 80.0, 100.0, 25.0)
    candidates = []
    if contract_path:
        candidates.append(Path(contract_path))
    for parent in Path(os.path.realpath(__file__)).parents:
        candidates.append(parent / 'contracts' / 'hydrodynamics_params.yaml')
    for c in candidates:
        if c.is_file():
            try:
                data = yaml.safe_load(c.read_text(encoding='utf-8')) or {}
                wl = data.get('actuation', {}).get('wrench_limits', {})
                return (
                    float(wl.get('fx_max', defaults[0])),
                    float(wl.get('fy_max', defaults[1])),
                    float(wl.get('fz_max', defaults[2])),
                    float(wl.get('tau_psi_max', defaults[3])),
                )
            except Exception:  # noqa: BLE001
                break
    return defaults


class RlPolicyNode(Node):
    def __init__(self) -> None:
        super().__init__('rl_policy_node')

        self.declare_parameter('model_path', '')
        self.declare_parameter('contract_path', '')
        self.declare_parameter('action_scale', 1.0)
        self.declare_parameter('obs_timeout_sec', 1.0)

        model_param = str(self.get_parameter('model_path').value).strip()
        contract_param = str(self.get_parameter('contract_path').value).strip()
        self._action_scale = float(self.get_parameter('action_scale').value)
        self._obs_timeout = float(self.get_parameter('obs_timeout_sec').value)

        self._fx_max, self._fy_max, self._fz_max, self._tau_psi_max = _load_wrench_limits(
            contract_param
        )

        model_path = _resolve_model_path(model_param)
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path), sess_options=sess_opts, providers=['CPUExecutionProvider']
        )
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name
        input_shape = self._session.get_inputs()[0].shape
        self._expected_dim: Optional[int] = (
            int(input_shape[1]) if len(input_shape) > 1 and isinstance(input_shape[1], int) else None
        )

        self._last_obs_time: Optional[float] = None
        self._infer_count = 0
        self._latency_sum_ms = 0.0

        self.create_subscription(Float32MultiArray, '/rl/observation', self._obs_cb, 10)
        self._wrench_pub = self.create_publisher(WrenchStamped, '/cmd_wrench', 10)
        self.create_timer(0.25, self._watchdog_cb)

        self.get_logger().info(
            f'rl_policy_node ready | model={model_path.name} | obs_dim={self._expected_dim} | '
            f'limits=({self._fx_max}, {self._fy_max}, {self._fz_max}, {self._tau_psi_max})'
        )

    def _publish_wrench(self, fx: float, fy: float, fz: float, tau_psi: float) -> None:
        msg = WrenchStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.wrench.force.x = float(fx)
        msg.wrench.force.y = float(fy)
        msg.wrench.force.z = float(fz)
        msg.wrench.torque.x = 0.0
        msg.wrench.torque.y = 0.0
        msg.wrench.torque.z = float(tau_psi)
        self._wrench_pub.publish(msg)

    def _obs_cb(self, msg: Float32MultiArray) -> None:
        obs = np.asarray(msg.data, dtype=np.float32)
        if self._expected_dim is not None and obs.size != self._expected_dim:
            if obs.size > self._expected_dim:
                obs = obs[: self._expected_dim]
            else:
                self.get_logger().error(
                    f'Observation size mismatch: got {obs.size}, expected {self._expected_dim}',
                    throttle_duration_sec=5.0,
                )
                return

        t0 = perf_counter()
        action = self._session.run(
            [self._output_name], {self._input_name: obs.reshape(1, -1)}
        )[0][0]
        dt_ms = (perf_counter() - t0) * 1000.0

        action = np.clip(action, -1.0, 1.0) * self._action_scale
        self._publish_wrench(
            fx=float(action[0]) * self._fx_max,
            fy=float(action[1]) * self._fy_max,
            fz=float(action[2]) * self._fz_max,
            tau_psi=float(action[3]) * self._tau_psi_max,
        )

        self._last_obs_time = perf_counter()
        self._infer_count += 1
        self._latency_sum_ms += dt_ms
        if self._infer_count % 250 == 0:
            avg_ms = self._latency_sum_ms / 250.0
            self._latency_sum_ms = 0.0
            self.get_logger().info(f'[RL] avg ONNX inference latency: {avg_ms:.3f} ms')

    def _watchdog_cb(self) -> None:
        if self._last_obs_time is None:
            return
        if (perf_counter() - self._last_obs_time) > self._obs_timeout:
            self._publish_wrench(0.0, 0.0, 0.0, 0.0)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = RlPolicyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
