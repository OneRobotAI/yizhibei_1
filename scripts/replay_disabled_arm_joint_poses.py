#!/usr/bin/env python3
"""Replay a disabled-arm recording with joint-angle MoveJ commands.

The arm is enabled before replay and intentionally left enabled on exit.
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import time
from pathlib import Path
from typing import Any

try:
    import rclpy
    from lbot_arm_interfaces.srv import MoveJ, SetEnable
    from rclpy.node import Node
    from sensor_msgs.msg import JointState

    ROS_IMPORT_ERROR: ImportError | None = None
except ImportError as exc:  # pragma: no cover
    rclpy = None
    Node = object
    JointState = Any
    MoveJ = SetEnable = None
    ROS_IMPORT_ERROR = exc


DEFAULT_RECORDING = Path("calibration_data/disabled_arm_poses_20260627_182905")


class JointReplayNode(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("disabled_arm_joint_replay")
        self.args = args
        self.latest_joint_state: JointState | None = None
        self.create_subscription(JointState, args.joint_state_topic, self._on_joint_state, 10)
        self.enable_client = self.create_client(SetEnable, args.enable_service)
        self.move_joint_client = self.create_client(MoveJ, args.move_joint_service)

    def _on_joint_state(self, msg: JointState) -> None:
        self.latest_joint_state = msg

    def wait_until_ready(self) -> None:
        for client, name in [
            (self.enable_client, self.args.enable_service),
            (self.move_joint_client, self.args.move_joint_service),
        ]:
            if not client.wait_for_service(timeout_sec=self.args.service_timeout):
                raise RuntimeError(f"Service unavailable: {name}")
        if self.args.check_start_distance:
            self.wait_for_joint_state(self.args.joint_state_timeout)

    def wait_for_joint_state(self, timeout_sec: float) -> JointState:
        deadline = time.monotonic() + timeout_sec
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.latest_joint_state is not None:
                return self.latest_joint_state
        raise RuntimeError(f"Timed out waiting for {self.args.joint_state_topic}")

    def set_enable(self, enable: bool) -> None:
        request = SetEnable.Request()
        request.enable = bool(enable)
        future = self.enable_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=self.args.service_timeout)
        if not future.done() or future.result() is None:
            raise RuntimeError(f"set_enable({enable}) timed out")
        if not future.result().success:
            raise RuntimeError(f"set_enable({enable}) was rejected")

    def move_joint(self, joints: list[float], timeout_sec: float) -> str:
        request = MoveJ.Request()
        request.joints = [float(value) for value in joints]
        request.speed = float(self.args.speed)
        request.acce = float(self.args.accel)
        request.block = True
        future = self.move_joint_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout_sec)
        if not future.done() or future.result() is None:
            return "timeout"
        return "success" if future.result().success else "rejected"


def recording_file(path: Path) -> Path:
    return path / "poses.json" if path.is_dir() else path


def load_recording(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    file_path = recording_file(path)
    with file_path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    metadata = data.get("metadata", {})
    samples = data.get("samples", [])
    if not isinstance(metadata, dict) or not isinstance(samples, list):
        raise ValueError(f"{file_path} is not a disabled-arm poses.json recording")
    return metadata, samples


def sample_joints(sample: dict[str, Any]) -> list[float] | None:
    joint_state = sample.get("joint_state")
    if not isinstance(joint_state, dict):
        return None
    joints = joint_state.get("position")
    if not isinstance(joints, list) or len(joints) < 7:
        return None
    values = [float(value) for value in joints[:7]]
    if not all(math.isfinite(value) for value in values):
        return None
    return values


def sample_index(sample: dict[str, Any], fallback: int) -> int:
    try:
        return int(sample.get("index", fallback))
    except (TypeError, ValueError):
        return fallback


def parse_joint_list(text: str) -> list[float]:
    try:
        values = [float(value.strip()) for value in text.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated joint values.") from exc
    if len(values) != 7 or not all(math.isfinite(value) for value in values):
        raise argparse.ArgumentTypeError("Expected exactly seven finite joint values.")
    return values


def target_waypoints(args: argparse.Namespace) -> list[dict[str, Any]] | None:
    if args.target_joints_rad is None and args.target_joints_deg is None:
        return None
    joints = args.target_joints_rad
    if args.target_joints_deg is not None:
        joints = [math.radians(value) for value in args.target_joints_deg]
    assert joints is not None
    return [
        {
            "index": "target",
            "elapsed_sec": 0.0,
            "joints": joints,
        }
    ]


def extract_waypoints(samples: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    selected = samples[args.start_index : args.end_index : args.stride]
    waypoints: list[dict[str, Any]] = []
    previous_joints: list[float] | None = None
    for fallback_index, sample in enumerate(selected, start=args.start_index):
        index = sample_index(sample, fallback_index)
        if args.stop_frame is not None and index > args.stop_frame:
            continue
        joints = sample_joints(sample)
        if joints is None:
            continue
        if (
            previous_joints is not None
            and args.min_joint_delta > 0.0
            and joint_distance(previous_joints, joints) < args.min_joint_delta
        ):
            continue
        waypoints.append(
            {
                "index": index,
                "elapsed_sec": float(sample.get("elapsed_sec", 0.0)),
                "joints": joints,
            }
        )
        previous_joints = joints

    if not waypoints:
        raise ValueError("No usable joint waypoints found in the selected sample range")
    return waypoints


def validate_waypoints(waypoints: list[dict[str, Any]], max_step: float) -> None:
    if max_step <= 0.0:
        return
    for previous, current in zip(waypoints, waypoints[1:]):
        delta = joint_distance(previous["joints"], current["joints"])
        if delta > max_step:
            raise ValueError(
                f"Joint jump {delta:.3f} rad from sample {previous['index']} "
                f"to {current['index']} exceeds --max-joint-step {max_step:.3f}"
            )


def joint_distance(left: list[float], right: list[float]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right)))


def make_arm_paths(namespace: str, arm: str) -> dict[str, str]:
    ns = namespace.strip("/")
    prefix = f"/{ns}/{arm}" if ns else f"/{arm}"
    return {
        "joint_state_topic": f"{prefix}/joint_states",
        "enable_service": f"{prefix}/set_enable",
        "move_joint_service": f"{prefix}/move_joint",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay a disabled-arm recording through MoveJ joint-angle commands."
    )
    parser.add_argument(
        "recording",
        nargs="?",
        type=Path,
        default=DEFAULT_RECORDING,
        help="Recording directory or poses.json file.",
    )
    parser.add_argument("--namespace", default=None, help="Override namespace from recording.")
    parser.add_argument(
        "--arm",
        choices=["left_arm", "right_arm"],
        default=None,
        help="Override arm from recording.",
    )
    parser.add_argument("--joint-state-topic", default=None)
    parser.add_argument("--enable-service", default=None)
    parser.add_argument("--move-joint-service", default=None)
    parser.add_argument(
        "--start-index",
        type=int,
        default=50,
        help="First recorded sample index to replay; default skips the first 30 samples.",
    )
    parser.add_argument("--end-index", type=int, default=None)
    parser.add_argument(
        "--stop-frame",
        type=int,
        default=None,
        help="Stop replay after this recorded sample index/frame, inclusive.",
    )
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument(
        "--min-joint-delta",
        type=float,
        default=0.0,
        help="Skip waypoints whose 7D joint change is below this threshold in radians.",
    )
    parser.add_argument(
        "--max-joint-step",
        type=float,
        default=0.30,
        help="Abort if adjacent replay waypoints jump more than this many radians; use 0 to disable.",
    )
    parser.add_argument(
        "--max-start-distance",
        type=float,
        default=2.50,
        help="Abort if current joints are farther than this from the first waypoint; use 0 to disable.",
    )
    parser.add_argument(
        "--check-start-distance",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compare current joints with the first waypoint before replay.",
    )
    parser.add_argument("--speed", type=float, default=0.4)
    parser.add_argument("--accel", type=float, default=0.40)
    parser.add_argument("--settle-sec", type=float, default=0.02)
    parser.add_argument("--service-timeout", type=float, default=5.0)
    parser.add_argument("--joint-state-timeout", type=float, default=10.0)
    parser.add_argument("--move-timeout", type=float, default=20.0)
    parser.add_argument(
        "--target-joints-rad",
        type=parse_joint_list,
        default=None,
        help="Move directly to these seven joint values in radians instead of replaying samples.",
    )
    parser.add_argument(
        "--target-joints-deg",
        type=parse_joint_list,
        default=None,
        help="Move directly to these seven joint values in degrees instead of replaying samples.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the planned replay without enabling or moving the arm.",
    )
    args = parser.parse_args()
    if args.start_index < 0:
        raise SystemExit("--start-index must be non-negative.")
    if args.end_index is not None and args.end_index <= args.start_index:
        raise SystemExit("--end-index must be greater than --start-index.")
    if args.stop_frame is not None and args.stop_frame < 0:
        raise SystemExit("--stop-frame must be non-negative.")
    if args.stride < 1:
        raise SystemExit("--stride must be at least 1.")
    if args.min_joint_delta < 0.0:
        raise SystemExit("--min-joint-delta must be non-negative.")
    if args.speed <= 0.0 or args.accel <= 0.0:
        raise SystemExit("--speed and --accel must be positive.")
    if args.settle_sec < 0.0:
        raise SystemExit("--settle-sec must be non-negative.")
    if args.target_joints_rad is not None and args.target_joints_deg is not None:
        raise SystemExit("Use only one of --target-joints-rad or --target-joints-deg.")
    return args


def fill_endpoint_args(args: argparse.Namespace, metadata: dict[str, Any]) -> None:
    namespace = args.namespace
    if namespace is None:
        namespace = str(metadata.get("namespace", "robot1"))
    arm = args.arm
    if arm is None:
        arm = str(metadata.get("arm", "right_arm"))
    if arm not in {"left_arm", "right_arm"}:
        raise ValueError(f"Unsupported arm in recording metadata: {arm!r}")

    paths = make_arm_paths(namespace, arm)
    args.namespace = namespace
    args.arm = arm
    for name, value in paths.items():
        if getattr(args, name) is None:
            setattr(args, name, value)


def print_summary(args: argparse.Namespace, metadata: dict[str, Any], waypoints: list[dict[str, Any]]) -> None:
    first = waypoints[0]
    last = waypoints[-1]
    print(f"Recording: {recording_file(args.recording)}")
    print(f"Recorded samples: {metadata.get('sample_count', '<unknown>')}")
    print(f"Replay waypoints: {len(waypoints)}")
    print(f"Arm: {args.namespace}/{args.arm}")
    print(f"MoveJ service: {args.move_joint_service}")
    print(f"Start index: {args.start_index}")
    print(f"First sample: {first['index']} elapsed={first['elapsed_sec']:.3f}s")
    print(f"Last sample:  {last['index']} elapsed={last['elapsed_sec']:.3f}s")
    print(f"Speed/acce: {args.speed:g}/{args.accel:g}")


def main() -> None:
    args = parse_args()
    metadata, samples = load_recording(args.recording)
    fill_endpoint_args(args, metadata)
    waypoints = target_waypoints(args) or extract_waypoints(samples, args)
    validate_waypoints(waypoints, args.max_joint_step)
    print_summary(args, metadata, waypoints)

    if args.dry_run:
        print("Dry run only; no enable or motion commands were sent.")
        return

    if ROS_IMPORT_ERROR is not None:
        raise SystemExit(
            "ROS2/lbot imports failed. Run with the system ROS Python after sourcing lbot_ws:\n"
            "  conda deactivate\n"
            "  source /opt/ros/jazzy/setup.bash\n"
            "  source /home/zach/yizhibei/lbot_ws/install/setup.bash\n"
            "  /usr/bin/python3 scripts/replay_disabled_arm_joint_poses.py\n"
            f"Import error: {ROS_IMPORT_ERROR}"
        )

    rclpy.init()
    node = JointReplayNode(args)
    try:
        node.wait_until_ready()
        if args.check_start_distance and args.max_start_distance > 0.0:
            joint_state = node.wait_for_joint_state(args.joint_state_timeout)
            current_joints = [float(value) for value in joint_state.position[:7]]
            start_distance = joint_distance(current_joints, waypoints[0]["joints"])
            print(f"Current-to-first joint distance: {start_distance:.3f} rad")
            if start_distance > args.max_start_distance:
                raise RuntimeError(
                    f"Current joints are {start_distance:.3f} rad from the first waypoint, "
                    f"exceeding --max-start-distance {args.max_start_distance:.3f}; no motion sent"
                )

        print("Enabling arm with set_enable(true)...")
        node.set_enable(True)
        print("Arm enabled. Replaying joint waypoints.")
        for ordinal, waypoint in enumerate(waypoints, start=1):
            print(
                f"[{ordinal}/{len(waypoints)}] sample={waypoint['index']} "
                f"elapsed={waypoint['elapsed_sec']:.3f}s"
            )
            status = node.move_joint(waypoint["joints"], args.move_timeout)
            if status == "timeout":
                raise RuntimeError("MoveJ timed out. Inspect the robot before retrying.")
            if status != "success":
                raise RuntimeError(f"MoveJ was rejected at sample {waypoint['index']}.")
            if args.settle_sec > 0.0:
                time.sleep(args.settle_sec)

        print("Replay finished. Arm remains enabled; exiting without disabling.")
    except KeyboardInterrupt:
        print("\nCtrl+C received. Arm remains enabled; exiting without disabling.")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.default_int_handler)
    main()
