#!/usr/bin/env python3
"""Measure bridged sensor rates using message simulation timestamps."""

from __future__ import annotations

import argparse
import json
import struct
import time
import zlib
from pathlib import Path

import rclpy
from geometry_msgs.msg import TwistWithCovarianceStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import FluidPressure, Image, Imu, PointCloud2


class SensorRateProbe(Node):
    TOPICS = {
        "/imu/data": Imu,
        "/dvl/vel": TwistWithCovarianceStamped,
        "/depth": FluidPressure,
        "/cam/rgb": Image,
        "/sonar": PointCloud2,
    }

    def __init__(self) -> None:
        super().__init__("auv_sensor_rate_probe")
        self.stamps: dict[str, list[float]] = {topic: [] for topic in self.TOPICS}
        self.details: dict[str, dict[str, object]] = {}
        self.camera_output: Path | None = None
        self._camera_saved = False
        self._sensor_subscriptions = [
            self.create_subscription(message_type, topic, self._callback(topic), qos_profile_sensor_data)
            for topic, message_type in self.TOPICS.items()
        ]

    def _callback(self, topic: str):
        def record(message) -> None:
            stamp = message.header.stamp
            self.stamps[topic].append(stamp.sec + stamp.nanosec / 1e9)
            self.details.setdefault(topic, {})["frame_id"] = message.header.frame_id
            if topic == "/cam/rgb":
                self.details[topic].update({
                    "width": message.width,
                    "height": message.height,
                    "encoding": message.encoding,
                    "step_bytes": message.step,
                    "data_bytes": len(message.data),
                })
                if self.camera_output and not self._camera_saved:
                    self._save_camera_png(message)
            elif topic == "/sonar":
                self.details[topic].update({
                    "width": message.width,
                    "height": message.height,
                    "point_step_bytes": message.point_step,
                    "data_bytes": len(message.data),
                })

        return record

    @staticmethod
    def _png_chunk(kind: bytes, payload: bytes) -> bytes:
        body = kind + payload
        return struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    def _save_camera_png(self, message: Image) -> None:
        if message.encoding != "rgb8" or message.step < message.width * 3:
            self.get_logger().warning(f"Cannot save camera encoding {message.encoding!r} as RGB PNG")
            return
        rows = b"".join(
            b"\x00" + bytes(message.data[row * message.step : row * message.step + message.width * 3])
            for row in range(message.height)
        )
        ihdr = struct.pack(">IIBBBBB", message.width, message.height, 8, 2, 0, 0, 0)
        png = (
            b"\x89PNG\r\n\x1a\n"
            + self._png_chunk(b"IHDR", ihdr)
            + self._png_chunk(b"IDAT", zlib.compress(rows))
            + self._png_chunk(b"IEND", b"")
        )
        self.camera_output.parent.mkdir(parents=True, exist_ok=True)
        self.camera_output.write_bytes(png)
        self._camera_saved = True
        self.get_logger().info(f"Saved camera frame to {self.camera_output}")

    def summary(self) -> dict[str, object]:
        result: dict[str, object] = {}
        for topic, stamps in self.stamps.items():
            ordered = sorted(stamps)
            elapsed = ordered[-1] - ordered[0] if len(ordered) > 1 else 0.0
            result[topic] = {
                "message_count": len(ordered),
                "sim_time_start_s": ordered[0] if ordered else None,
                "sim_time_end_s": ordered[-1] if ordered else None,
                "sim_time_span_s": elapsed,
                "rate_hz_sim_time": (len(ordered) - 1) / elapsed if elapsed > 0 else 0.0,
                **self.details.get(topic, {}),
            }
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=20.0, help="Wall-time measurement duration")
    parser.add_argument("--output", type=Path, required=True, help="JSON summary output path")
    parser.add_argument("--camera-output", type=Path, help="Optional path for the first RGB camera frame (PNG)")
    args = parser.parse_args()

    rclpy.init()
    node = SensorRateProbe()
    node.camera_output = args.camera_output
    deadline = time.monotonic() + args.duration
    try:
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        report = {
            "measurement_wall_duration_s": args.duration,
            "rate_basis": "ROS message header timestamps (simulation time)",
            "sensors": node.summary(),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
