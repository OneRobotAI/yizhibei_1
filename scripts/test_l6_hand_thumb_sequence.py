#!/usr/bin/env python3
"""Keyboard-controlled L6 dexterous hand thumb-deviation test."""

from __future__ import annotations

import argparse
import time
from typing import Any

try:
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import UInt8MultiArray

    ROS_IMPORT_ERROR: ImportError | None = None
except ImportError as exc:  # pragma: no cover
    rclpy = None
    Node = object
    UInt8MultiArray = Any
    ROS_IMPORT_ERROR = exc


JOINT_COUNT = 6


def clamp_u8_arg(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{value!r} is not an integer") from exc
    if not 0 <= parsed <= 255:
        raise argparse.ArgumentTypeError("value must be in [0, 255]")
    return parsed


def normalize_namespace(namespace: str) -> str:
    if not namespace or namespace == "/":
        return ""
    if not namespace.startswith("/"):
        namespace = "/" + namespace
    return namespace.rstrip("/")


class L6HandThumbSequence(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("test_l6_hand_thumb_sequence")
        self.args = args

        robot_namespace = normalize_namespace(args.robot_namespace)
        hand_prefix = f"{args.hand_side}_hand"
        topic_prefix = f"{robot_namespace}/{hand_prefix}" if robot_namespace else hand_prefix

        self.speed_pub = self.create_publisher(UInt8MultiArray, f"{topic_prefix}/set_l6_speed", 10)
        self.force_pub = self.create_publisher(UInt8MultiArray, f"{topic_prefix}/set_l6_force", 10)
        self.joint_pub = self.create_publisher(UInt8MultiArray, f"{topic_prefix}/set_l6_joint", 10)

        self.get_logger().info(
            f"Testing {args.hand_side} L6 hand on namespace {robot_namespace or '/'}"
        )
        self.get_logger().info(f"Joint topic: {topic_prefix}/set_l6_joint")

    def run(self) -> None:
        time.sleep(self.args.start_delay)
        self.publish_repeated(self.speed_pub, [self.args.speed_value] * JOINT_COUNT, "speed")
        self.publish_repeated(self.force_pub, [self.args.force_value] * JOINT_COUNT, "force")

        thumb_turn = [self.args.open_value] * JOINT_COUNT
        thumb_turn[self.args.thumb_deviation_index] = self.args.thumb_deviation_value
        self.publish_repeated(self.joint_pub, thumb_turn, "turn thumb")

        close_pose = [self.args.close_value] * JOINT_COUNT
        close_pose[self.args.thumb_deviation_index] = self.args.thumb_deviation_value
        open_pose = [self.args.open_value] * JOINT_COUNT
        open_pose[self.args.thumb_deviation_index] = self.args.thumb_deviation_value

        next_is_close = True
        print("\nThumb deviation sent.")
        print("Press Enter to close, press Enter again to open. Type q then Enter to exit.")
        while rclpy.ok():
            action = "close" if next_is_close else "open"
            command = input(f"Press Enter to {action} > ")
            if command.strip().lower() in {"q", "quit", "exit"}:
                break
            if next_is_close:
                self.publish_repeated(self.joint_pub, close_pose, "close")
            else:
                self.publish_repeated(self.joint_pub, open_pose, "open")
            next_is_close = not next_is_close

    def publish_repeated(self, publisher: Any, values: list[int], label: str) -> None:
        msg = UInt8MultiArray()
        msg.data = [int(value) for value in values]
        for _ in range(self.args.repeat):
            publisher.publish(msg)
            rclpy.spin_once(self, timeout_sec=0.05)
            time.sleep(self.args.publish_interval)
        self.get_logger().info(f"Published {label}: {msg.data}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Publish thumb deviation once, then use Enter to alternate close/open. "
            "L6 order is assumed to be [thumb bend, thumb yaw, index, middle, ring, little]."
        )
    )
    parser.add_argument("--robot-namespace", default="/robot1")
    parser.add_argument("--hand-side", choices=("left", "right"), default="right")
    parser.add_argument("--thumb-deviation-index", type=int, default=1, help="0-based L6 index for thumb yaw.")
    parser.add_argument("--thumb-deviation-value", type=clamp_u8_arg, default=50)
    parser.add_argument("--close-value", type=clamp_u8_arg, default=0)
    parser.add_argument("--open-value", type=clamp_u8_arg, default=255)
    parser.add_argument("--speed-value", type=clamp_u8_arg, default=50)
    parser.add_argument("--force-value", type=clamp_u8_arg, default=50)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--start-delay", type=float, default=0.5)
    parser.add_argument("--publish-interval", type=float, default=0.1)
    args = parser.parse_args()

    if not 0 <= args.thumb_deviation_index < JOINT_COUNT:
        raise SystemExit(f"--thumb-deviation-index must be in [0, {JOINT_COUNT - 1}].")
    if args.repeat < 1:
        raise SystemExit("--repeat must be at least 1.")
    if args.start_delay < 0 or args.publish_interval < 0:
        raise SystemExit("Delay and interval values must be non-negative.")
    return args


def main() -> None:
    args = parse_args()
    if ROS_IMPORT_ERROR is not None:
        raise SystemExit(
            "Missing ROS2 Python modules. Run:\n"
            "  source /opt/ros/jazzy/setup.bash\n"
            "  source /home/zach/yizhibei/lbot_ws/install/setup.bash\n"
            f"Import error: {ROS_IMPORT_ERROR}"
        )

    rclpy.init()
    node = L6HandThumbSequence(args)
    try:
        node.run()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
