#!/usr/bin/env python3
"""Smoke test Orbbec/Gemini2 ROS 2 image topics.

Run with the system ROS 2 Python environment, not a conda Python:

  source /opt/ros/jazzy/setup.bash
  python3 scripts/test_orbbec_ros2_topics.py
"""

from __future__ import annotations

import argparse
import statistics
import time
from dataclasses import dataclass, field

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

try:
    import numpy as np
except Exception:  # pragma: no cover - optional runtime dependency
    np = None


@dataclass
class ImageStats:
    count: int = 0
    first_time: float | None = None
    last_time: float | None = None
    encodings: set[str] = field(default_factory=set)
    sizes: set[tuple[int, int]] = field(default_factory=set)
    depth_medians: list[float] = field(default_factory=list)

    def mark(self, msg: Image) -> None:
        now = time.monotonic()
        self.count += 1
        self.first_time = now if self.first_time is None else self.first_time
        self.last_time = now
        self.encodings.add(msg.encoding)
        self.sizes.add((msg.width, msg.height))

    @property
    def fps(self) -> float:
        if self.count < 2 or self.first_time is None or self.last_time is None:
            return 0.0
        elapsed = self.last_time - self.first_time
        return 0.0 if elapsed <= 0.0 else (self.count - 1) / elapsed


class OrbbecTopicTester(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("orbbec_ros2_topic_tester")
        self.args = args
        self.color = ImageStats()
        self.depth = ImageStats()
        self.camera_info: CameraInfo | None = None

        self.create_subscription(Image, args.color_topic, self.on_color, 10)
        self.create_subscription(Image, args.depth_topic, self.on_depth, 10)
        self.create_subscription(CameraInfo, args.camera_info_topic, self.on_camera_info, 10)

        self.deadline = time.monotonic() + args.seconds
        self.create_timer(1.0, self.report)
        self.get_logger().info("Waiting for camera topics...")
        self.get_logger().info(f"color:       {args.color_topic}")
        self.get_logger().info(f"depth:       {args.depth_topic}")
        self.get_logger().info(f"camera_info: {args.camera_info_topic}")

    def on_color(self, msg: Image) -> None:
        self.color.mark(msg)

    def on_depth(self, msg: Image) -> None:
        self.depth.mark(msg)
        median = self.depth_median_m(msg)
        if median is not None:
            self.depth.depth_medians.append(median)

    def on_camera_info(self, msg: CameraInfo) -> None:
        if self.camera_info is None:
            self.get_logger().info(
                "CameraInfo received: "
                f"{msg.width}x{msg.height}, "
                f"fx={msg.k[0]:.3f}, fy={msg.k[4]:.3f}, "
                f"cx={msg.k[2]:.3f}, cy={msg.k[5]:.3f}"
            )
        self.camera_info = msg

    def depth_median_m(self, msg: Image) -> float | None:
        if np is None:
            return None
        if msg.encoding in ("16UC1", "mono16"):
            arr = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width)
            values = arr[arr > 0]
            if values.size == 0:
                return None
            return float(np.median(values)) / 1000.0
        if msg.encoding == "32FC1":
            arr = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width)
            values = arr[np.isfinite(arr) & (arr > 0.0)]
            if values.size == 0:
                return None
            return float(np.median(values))
        return None

    def report(self) -> None:
        color_sizes = ", ".join(f"{w}x{h}" for w, h in sorted(self.color.sizes)) or "-"
        depth_sizes = ", ".join(f"{w}x{h}" for w, h in sorted(self.depth.sizes)) or "-"
        depth_median = "-"
        if self.depth.depth_medians:
            depth_median = f"{statistics.median(self.depth.depth_medians[-10:]):.3f} m"

        self.get_logger().info(
            "status | "
            f"color={self.color.count} frames @ {self.color.fps:.1f} Hz "
            f"{color_sizes} {sorted(self.color.encodings)} | "
            f"depth={self.depth.count} frames @ {self.depth.fps:.1f} Hz "
            f"{depth_sizes} {sorted(self.depth.encodings)} "
            f"median_depth={depth_median} | "
            f"camera_info={'yes' if self.camera_info else 'no'}"
        )

        if time.monotonic() >= self.deadline:
            ok = self.color.count > 0 and self.depth.count > 0 and self.camera_info is not None
            if ok:
                self.get_logger().info("PASS: color, depth, and camera_info are all readable.")
            else:
                self.get_logger().error("FAIL: one or more required camera topics were not received.")
            rclpy.shutdown()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--color-topic", default="/camera/color/image_raw")
    parser.add_argument("--depth-topic", default="/camera/depth/image_raw")
    parser.add_argument("--camera-info-topic", default="/camera/color/camera_info")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rclpy.init()
    node = OrbbecTopicTester(args)
    rclpy.spin(node)


if __name__ == "__main__":
    main()
