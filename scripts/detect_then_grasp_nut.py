#!/usr/bin/env python3
"""Detect the dark nut, then move to the calibrated grasp pose.

This is an orchestration script. It runs detect_dark_nut_pose.py first, finds
the newly written result.json, and then runs move_ee_above_nut_top.py with that
specific result. Ctrl+C during the move is handled by the move script, which
disables the arm before exiting.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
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


L6_JOINT_COUNT = 6
DEFAULT_REPLAY_RECORDING = Path("calibration_data/disabled_arm_poses_20260627_202918")
DEFAULT_RETURN_RECORDING = Path("calibration_data/disabled_arm_poses_20260627_182905")
DEFAULT_RETURN_FRAME = 99
DEFAULT_PRE_RETURN_JOINTS_DEG = "16.18,6.18,-37.08,-84.53,-80.93,-5.50,25.08"


def result_paths(root: Path) -> set[Path]:
    return set(root.glob("dark_nut_*/result.json"))


def latest_usable_result(root: Path) -> Path:
    usable = []
    for path in sorted(root.glob("dark_nut_*/result.json"), key=lambda value: value.parent.name):
        try:
            with path.open("r", encoding="utf-8") as file:
                data = json.load(file)
        except (OSError, json.JSONDecodeError):
            continue
        if data.get("status") == "ok" and "position_base_median_m" in data.get("aggregate", {}):
            usable.append(path)
    if not usable:
        raise SystemExit(f"No usable detection result found under {root}")
    return usable[-1]


def stream_command(command: list[str]) -> tuple[int, str]:
    print("\n$", " ".join(command), flush=True)
    proc = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    output_lines: list[str] = []
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            output_lines.append(line)
        return proc.wait(), "".join(output_lines)
    except KeyboardInterrupt:
        proc.send_signal(signal.SIGINT)
        return proc.wait(), "".join(output_lines)


def wait_command(command: list[str]) -> int:
    print("\n$", " ".join(command), flush=True)
    proc = subprocess.Popen(command)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        proc.send_signal(signal.SIGINT)
        return proc.wait()


def append_option(command: list[str], name: str, value) -> None:
    if value is None:
        return
    command.extend([name, str(value)])


def format_u8_list(values: list[int]) -> str:
    return ",".join(str(value) for value in values)


class HandPublisher(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("detect_then_grasp_nut_hand_prepare")
        self.args = args
        self.speed_pub = self.create_publisher(UInt8MultiArray, args.hand_speed_topic, 10)
        self.force_pub = self.create_publisher(UInt8MultiArray, args.hand_force_topic, 10)
        self.joint_pub = self.create_publisher(UInt8MultiArray, args.hand_joint_topic, 10)

    def publish_prepare_close(self) -> None:
        self.publish_repeated(self.speed_pub, [self.args.hand_speed_value] * L6_JOINT_COUNT, "hand speed")
        self.publish_repeated(self.force_pub, [self.args.hand_force_value] * L6_JOINT_COUNT, "hand force")
        self.publish_repeated(self.joint_pub, hand_grasp_pose(self.args), "hand close before detection")
        self.wait_after_action("hand close before detection")

    def publish_prepare_open(self) -> None:
        self.publish_repeated(self.speed_pub, [self.args.hand_speed_value] * L6_JOINT_COUNT, "hand speed")
        self.publish_repeated(self.force_pub, [self.args.hand_force_value] * L6_JOINT_COUNT, "hand force")
        self.publish_repeated(self.joint_pub, hand_open_pose(self.args), "hand open with thumb deviation")
        self.wait_after_action("hand open")

    def publish_release(self) -> None:
        self.publish_repeated(self.speed_pub, [self.args.hand_speed_value] * L6_JOINT_COUNT, "hand speed")
        self.publish_repeated(self.force_pub, [self.args.hand_force_value] * L6_JOINT_COUNT, "hand force")
        self.publish_repeated(self.joint_pub, hand_open_pose(self.args), "hand release")
        self.wait_after_action("hand release")

    def publish_repeated(self, publisher: Any, values: list[int], label: str) -> None:
        msg = UInt8MultiArray()
        msg.data = [int(value) for value in values]
        for _ in range(self.args.hand_repeat):
            publisher.publish(msg)
            rclpy.spin_once(self, timeout_sec=0.05)
            time.sleep(self.args.hand_publish_interval)
        print(f"Published {label}: {msg.data}")

    def wait_after_action(self, label: str) -> None:
        if self.args.hand_action_delay > 0:
            print(f"Waiting {self.args.hand_action_delay:.1f}s after {label}.")
            time.sleep(self.args.hand_action_delay)


def hand_open_pose(args: argparse.Namespace) -> list[int]:
    pose = [args.hand_open_value] * L6_JOINT_COUNT
    pose[args.thumb_deviation_index] = args.thumb_deviation_value
    return pose


def hand_grasp_pose(args: argparse.Namespace) -> list[int]:
    pose = [args.hand_close_value] * L6_JOINT_COUNT
    pose[args.thumb_deviation_index] = args.thumb_deviation_value
    return pose


def prepare_hand(args: argparse.Namespace) -> None:
    if ROS_IMPORT_ERROR is not None:
        raise SystemExit(
            "Missing ROS2 Python modules for hand preparation. Run:\n"
            "  source /opt/ros/jazzy/setup.bash\n"
            "  source /home/zach/yizhibei/lbot_ws/install/setup.bash\n"
            f"Import error: {ROS_IMPORT_ERROR}"
        )

    print("\nPreparing hand before arm motion...")
    rclpy.init()
    node = HandPublisher(args)
    try:
        time.sleep(args.hand_start_delay)
        node.publish_prepare_open()
    finally:
        node.destroy_node()
        rclpy.shutdown()


def close_hand_before_detection(args: argparse.Namespace) -> None:
    if ROS_IMPORT_ERROR is not None:
        raise SystemExit(
            "Missing ROS2 Python modules for hand close before detection. Run:\n"
            "  source /opt/ros/jazzy/setup.bash\n"
            "  source /home/zach/yizhibei/lbot_ws/install/setup.bash\n"
            f"Import error: {ROS_IMPORT_ERROR}"
        )

    print("\nClosing hand before detection...")
    rclpy.init()
    node = HandPublisher(args)
    try:
        time.sleep(args.hand_start_delay)
        node.publish_prepare_close()
    finally:
        node.destroy_node()
        rclpy.shutdown()


def release_hand(args: argparse.Namespace) -> None:
    if ROS_IMPORT_ERROR is not None:
        raise SystemExit(
            "Missing ROS2 Python modules for hand release. Run:\n"
            "  source /opt/ros/jazzy/setup.bash\n"
            "  source /home/zach/yizhibei/lbot_ws/install/setup.bash\n"
            f"Import error: {ROS_IMPORT_ERROR}"
        )

    print("\nReleasing hand after trajectory replay...")
    rclpy.init()
    node = HandPublisher(args)
    try:
        time.sleep(args.hand_start_delay)
        node.publish_release()
    finally:
        node.destroy_node()
        rclpy.shutdown()


def detection_command(args: argparse.Namespace) -> list[str]:
    command = [
        sys.executable,
        "scripts/detect_dark_nut_pose.py",
        "--color-topic",
        args.color_topic,
        "--depth-topic",
        args.depth_topic,
        "--camera-info-topic",
        args.camera_info_topic,
        "--ee-pose-topic",
        args.ee_pose_topic,
        "--calibration",
        args.calibration,
        "--output-root",
        str(args.output_root),
        "--frames",
        str(args.frames),
        "--timeout",
        str(args.detect_timeout),
        "--roi",
        args.roi,
        "--morphology-size",
        str(args.morphology_size),
        "--min-depth",
        str(args.min_depth),
        "--max-depth",
        str(args.max_depth),
        "--upright-top-min-band-mm",
        str(args.upright_top_min_band_mm),
    ]
    return command


def move_command(args: argparse.Namespace, result_path: Path) -> list[str]:
    command = [
        sys.executable,
        "scripts/move_ee_above_nut_top.py",
        str(result_path),
        "--ee-pose-topic",
        args.ee_pose_topic,
        "--joint-state-topic",
        args.joint_state_topic,
        "--enable-service",
        args.enable_service,
        "--move-pose-service",
        args.move_pose_service,
        "--move-linear-service",
        args.move_linear_service,
        "--fk-service",
        args.fk_service,
        f"--bias={args.bias}",
        "--approach-height",
        str(args.approach_height),
        "--motion",
        args.motion,
        "--rpy-source",
        args.rpy_source,
        f"--fallback-rpy={args.fallback_rpy}",
        "--speed",
        str(args.speed),
        "--accel",
        str(args.accel),
        "--pose-timeout",
        str(args.pose_timeout),
        "--service-timeout",
        str(args.service_timeout),
        "--move-timeout",
        str(args.move_timeout),
        "--max-move-distance",
        str(args.max_move_distance),
        "--min-final-z",
        str(args.min_final_z),
    ]
    if args.above is not None:
        command.extend(["--above", str(args.above)])
    if not args.move_only:
        command.append("--exit-after-close")
    if args.close_hand:
        command.append("--close-hand")
        command.extend(["--hand-speed-topic", args.hand_speed_topic])
        command.extend(["--hand-force-topic", args.hand_force_topic])
        command.extend(["--hand-joint-topic", args.hand_joint_topic])
        command.extend(["--hand-speed-value", str(args.hand_speed_value)])
        command.extend(["--hand-force-value", str(args.hand_force_value)])
        command.extend(["--hand-grasp-pose", format_u8_list(hand_grasp_pose(args))])
        command.extend(["--hand-repeat", str(args.hand_repeat)])
        command.extend(["--hand-publish-interval", str(args.hand_publish_interval)])
        command.extend(["--hand-action-delay", str(args.hand_action_delay)])
    return command


def replay_command(args: argparse.Namespace) -> list[str]:
    command = [
        sys.executable,
        "scripts/replay_disabled_arm_joint_poses.py",
        str(args.replay_recording),
        "--start-index",
        str(args.replay_start_index),
        "--stride",
        str(args.replay_stride),
        "--speed",
        str(args.replay_speed),
        "--accel",
        str(args.replay_accel),
        "--settle-sec",
        str(args.replay_settle_sec),
        "--service-timeout",
        str(args.replay_service_timeout),
        "--joint-state-timeout",
        str(args.replay_joint_state_timeout),
        "--move-timeout",
        str(args.replay_move_timeout),
        "--max-joint-step",
        str(args.replay_max_joint_step),
        "--max-start-distance",
        str(args.replay_max_start_distance),
    ]
    if args.replay_end_index is not None:
        command.extend(["--end-index", str(args.replay_end_index)])
    if args.replay_stop_frame is not None:
        command.extend(["--stop-frame", str(args.replay_stop_frame)])
    if not args.replay_check_start_distance:
        command.append("--no-check-start-distance")
    return command


def return_command(args: argparse.Namespace) -> list[str]:
    command = [
        sys.executable,
        "scripts/replay_disabled_arm_joint_poses.py",
        str(args.return_recording),
        "--start-index",
        str(args.return_frame),
        "--stop-frame",
        str(args.return_frame),
        "--stride",
        "1",
        "--speed",
        str(args.return_speed),
        "--accel",
        str(args.return_accel),
        "--settle-sec",
        str(args.return_settle_sec),
        "--service-timeout",
        str(args.return_service_timeout),
        "--joint-state-timeout",
        str(args.return_joint_state_timeout),
        "--move-timeout",
        str(args.return_move_timeout),
        "--max-joint-step",
        "0",
        "--max-start-distance",
        str(args.return_max_start_distance),
    ]
    if not args.return_check_start_distance:
        command.append("--no-check-start-distance")
    return command


def pre_return_command(args: argparse.Namespace) -> list[str]:
    command = [
        sys.executable,
        "scripts/replay_disabled_arm_joint_poses.py",
        str(args.return_recording),
        "--target-joints-deg",
        args.pre_return_joints_deg,
        "--speed",
        str(args.return_speed),
        "--accel",
        str(args.return_accel),
        "--settle-sec",
        str(args.return_settle_sec),
        "--service-timeout",
        str(args.return_service_timeout),
        "--joint-state-timeout",
        str(args.return_joint_state_timeout),
        "--move-timeout",
        str(args.return_move_timeout),
        "--max-joint-step",
        "0",
        "--max-start-distance",
        str(args.return_max_start_distance),
    ]
    if not args.return_check_start_distance:
        command.append("--no-check-start-distance")
    return command


def result_from_detection_output(output: str) -> Path | None:
    match = re.search(r"Detection saved to:\s*(\S+)", output)
    if not match:
        return None
    return Path(match.group(1)) / "result.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--skip-detection", action="store_true", help="Use the latest existing result.json.")
    parser.add_argument("--detect-only", action="store_true", help="Run detection and stop before moving.")
    parser.add_argument("--move-only", action="store_true", help="Run detection/motion/grasp but skip trajectory replay and hand release.")

    parser.add_argument("--color-topic", default="/camera/color/image_raw")
    parser.add_argument("--depth-topic", default="/camera/depth/image_raw")
    parser.add_argument("--camera-info-topic", default="/camera/color/camera_info")
    parser.add_argument("--ee-pose-topic", default="/robot1/right_arm/pose_states")
    parser.add_argument("--calibration", default="calibration_data/auto_handeye_20260626_210112/T_ee_camera_park.json")
    parser.add_argument("--output-root", type=Path, default=Path("detection_data"))
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--detect-timeout", type=float, default=0.0, help="Seconds to wait for detection frames; 0 waits forever.")
    parser.add_argument("--max-sync-delta", type=float, default=0.15)
    parser.add_argument("--depth-scale", type=float, default=0.001)
    parser.add_argument("--max-gray", type=int, default=100)
    parser.add_argument("--min-area", type=float, default=200.0)
    parser.add_argument("--max-area-fraction", type=float, default=0.15)
    parser.add_argument("--roi", default="0,0,1,1")
    parser.add_argument("--morphology-size", type=int, default=5)
    parser.add_argument("--min-depth", type=float, default=0.10)
    parser.add_argument("--max-depth", type=float, default=2.0)
    parser.add_argument("--upright-top-min-band-mm", type=float, default=8.0)

    parser.add_argument("--joint-state-topic", default="/robot1/right_arm/joint_states")
    parser.add_argument("--enable-service", default="/robot1/right_arm/set_enable")
    parser.add_argument("--move-pose-service", default="/robot1/right_arm/move_pose")
    parser.add_argument("--move-linear-service", default="/robot1/right_arm/move_linear")
    parser.add_argument("--fk-service", default="/robot1/right_arm/forward_kinematics")
    parser.add_argument("--bias", default="-0.048780,-0.010298,0.079596")
    parser.add_argument("--above", type=float, default=None, help="Override bias and target straight above the detection.")
    parser.add_argument("--approach-height", type=float, default=0.04)
    parser.add_argument("--motion", choices=("pose", "linear"), default="linear")
    parser.add_argument("--rpy-source", choices=("pose", "fk", "fallback"), default="pose")
    parser.add_argument("--fallback-rpy", default="-0.865,-0.066,1.728")
    parser.add_argument("--speed", type=float, default=0.02)
    parser.add_argument("--accel", type=float, default=0.02)
    parser.add_argument("--pose-timeout", type=float, default=0.0, help="Seconds to wait for pose; 0 waits forever.")
    parser.add_argument("--service-timeout", type=float, default=0.0, help="Seconds to wait for services; 0 waits forever.")
    parser.add_argument("--move-timeout", type=float, default=0.0, help="Seconds to wait for each move; 0 waits forever.")
    parser.add_argument("--max-move-distance", type=float, default=0.50)
    parser.add_argument("--min-final-z", type=float, default=-0.344)

    parser.add_argument(
        "--close-hand",
        dest="close_hand",
        action="store_true",
        help="Enable hand close-before-detection, open-before-motion, and close-after-final-target.",
    )
    parser.add_argument("--no-close-hand", dest="close_hand", action="store_false", help="Do not send L6 hand commands.")
    parser.set_defaults(close_hand=True)
    parser.add_argument("--hand-speed-topic", default="/robot1/right_hand/set_l6_speed")
    parser.add_argument("--hand-force-topic", default="/robot1/right_hand/set_l6_force")
    parser.add_argument("--hand-joint-topic", default="/robot1/right_hand/set_l6_joint")
    parser.add_argument("--hand-speed-value", type=int, default=50)
    parser.add_argument("--hand-force-value", type=int, default=50)
    parser.add_argument("--thumb-deviation-index", type=int, default=1)
    parser.add_argument("--thumb-deviation-value", type=int, default=50)
    parser.add_argument("--hand-open-value", type=int, default=255)
    parser.add_argument("--hand-close-value", type=int, default=0)
    parser.add_argument("--hand-repeat", type=int, default=3)
    parser.add_argument("--hand-publish-interval", type=float, default=0.1)
    parser.add_argument("--hand-start-delay", type=float, default=0.5)
    parser.add_argument("--hand-action-delay", type=float, default=10.0)

    parser.add_argument("--replay-recording", type=Path, default=DEFAULT_REPLAY_RECORDING)
    parser.add_argument("--replay-start-index", type=int, default=0)
    parser.add_argument("--replay-end-index", type=int, default=None)
    parser.add_argument(
        "--replay-stop-frame",
        type=int,
        default=90,
        help="Stop trajectory replay after this recorded sample index/frame, inclusive.",
    )
    parser.add_argument("--replay-stride", type=int, default=1)
    parser.add_argument("--replay-speed", type=float, default=0.4)
    parser.add_argument("--replay-accel", type=float, default=0.40)
    parser.add_argument("--replay-settle-sec", type=float, default=0.02)
    parser.add_argument("--replay-service-timeout", type=float, default=5.0)
    parser.add_argument("--replay-joint-state-timeout", type=float, default=10.0)
    parser.add_argument("--replay-move-timeout", type=float, default=20.0)
    parser.add_argument("--replay-max-joint-step", type=float, default=0.30)
    parser.add_argument("--replay-max-start-distance", type=float, default=2.50)
    parser.add_argument(
        "--replay-check-start-distance",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    parser.add_argument(
        "--return-after-release",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="After releasing the hand, MoveJ to --return-frame from --return-recording.",
    )
    parser.add_argument(
        "--pre-return-target",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Before returning to --return-frame, first MoveJ to --pre-return-joints-deg.",
    )
    parser.add_argument(
        "--pre-return-joints-deg",
        default=DEFAULT_PRE_RETURN_JOINTS_DEG,
        help="Seven comma-separated joint angles in degrees.",
    )
    parser.add_argument("--return-recording", type=Path, default=DEFAULT_RETURN_RECORDING)
    parser.add_argument("--return-frame", type=int, default=DEFAULT_RETURN_FRAME)
    parser.add_argument("--return-speed", type=float, default=0.4)
    parser.add_argument("--return-accel", type=float, default=0.40)
    parser.add_argument("--return-settle-sec", type=float, default=0.02)
    parser.add_argument("--return-service-timeout", type=float, default=5.0)
    parser.add_argument("--return-joint-state-timeout", type=float, default=10.0)
    parser.add_argument("--return-move-timeout", type=float, default=20.0)
    parser.add_argument("--return-max-start-distance", type=float, default=2.50)
    parser.add_argument(
        "--return-check-start-distance",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()

    for name in (
        "hand_speed_value",
        "hand_force_value",
        "thumb_deviation_value",
        "hand_open_value",
        "hand_close_value",
    ):
        value = getattr(args, name)
        if not 0 <= value <= 255:
            raise SystemExit(f"--{name.replace('_', '-')} must be in [0, 255].")
    if not 0 <= args.thumb_deviation_index < L6_JOINT_COUNT:
        raise SystemExit(f"--thumb-deviation-index must be in [0, {L6_JOINT_COUNT - 1}].")
    if args.hand_repeat < 1:
        raise SystemExit("--hand-repeat must be at least 1.")
    if args.hand_publish_interval < 0 or args.hand_start_delay < 0 or args.hand_action_delay < 0:
        raise SystemExit("Hand delay and interval values must be non-negative.")
    if args.replay_start_index < 0:
        raise SystemExit("--replay-start-index must be non-negative.")
    if args.replay_end_index is not None and args.replay_end_index <= args.replay_start_index:
        raise SystemExit("--replay-end-index must be greater than --replay-start-index.")
    if args.replay_stop_frame is not None and args.replay_stop_frame < 0:
        raise SystemExit("--replay-stop-frame must be non-negative.")
    if args.replay_stride < 1:
        raise SystemExit("--replay-stride must be at least 1.")
    for name in (
        "replay_speed",
        "replay_accel",
        "replay_service_timeout",
        "replay_joint_state_timeout",
        "replay_move_timeout",
    ):
        if getattr(args, name) <= 0:
            raise SystemExit(f"--{name.replace('_', '-')} must be positive.")
    if args.replay_settle_sec < 0:
        raise SystemExit("--replay-settle-sec must be non-negative.")
    if args.replay_max_joint_step < 0 or args.replay_max_start_distance < 0:
        raise SystemExit("Replay distance limits must be non-negative.")
    if args.return_frame < 0:
        raise SystemExit("--return-frame must be non-negative.")
    for name in (
        "return_speed",
        "return_accel",
        "return_service_timeout",
        "return_joint_state_timeout",
        "return_move_timeout",
    ):
        if getattr(args, name) <= 0:
            raise SystemExit(f"--{name.replace('_', '-')} must be positive.")
    if args.return_settle_sec < 0 or args.return_max_start_distance < 0:
        raise SystemExit("Return delay and distance limit values must be non-negative.")
    try:
        pre_return_values = [float(value.strip()) for value in args.pre_return_joints_deg.split(",")]
    except ValueError:
        raise SystemExit("--pre-return-joints-deg must contain comma-separated numbers.") from None
    if len(pre_return_values) != 7 or not all(math.isfinite(value) for value in pre_return_values):
        raise SystemExit("--pre-return-joints-deg must contain exactly seven finite values.")
    return args


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    if args.skip_detection:
        result_path = latest_usable_result(args.output_root)
        print(f"Using existing detection: {result_path}")
    else:
        if args.close_hand:
            close_hand_before_detection(args)
        before = result_paths(args.output_root)
        returncode, output = stream_command(detection_command(args))
        if returncode != 0:
            raise SystemExit(returncode)
        parsed = result_from_detection_output(output)
        after = result_paths(args.output_root)
        created = sorted(after - before, key=lambda value: value.parent.name)
        result_path = parsed or (created[-1] if created else latest_usable_result(args.output_root))

    print(f"\nDetection result selected: {result_path}")
    if args.detect_only:
        print("Detect-only mode: stopping before motion.")
        return

    if args.close_hand:
        prepare_hand(args)

    returncode = wait_command(move_command(args, result_path))
    if returncode != 0:
        raise SystemExit(returncode)
    if args.move_only:
        print("Move-only mode: skipping trajectory replay and hand release.")
        return

    returncode = wait_command(replay_command(args))
    if returncode != 0:
        raise SystemExit(returncode)

    if args.close_hand:
        release_hand(args)

    if args.return_after_release:
        if args.pre_return_target:
            returncode = wait_command(pre_return_command(args))
            if returncode != 0:
                raise SystemExit(returncode)
        returncode = wait_command(return_command(args))
        if returncode != 0:
            raise SystemExit(returncode)


if __name__ == "__main__":
    main()
