#!/usr/bin/env python3
"""Move the right arm to a calibrated offset from the detected nut top.

The script preserves the current RPY, enables the arm on startup, linearly moves
to an approach pose above the calibrated target, descends vertically to the
target, then stays alive until Ctrl+C. On exit it disables the arm.
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import time
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_TOP_TO_EE_BIAS_M = np.array([-0.048780, -0.010298, 0.079596], dtype=np.float64)

try:
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    from std_msgs.msg import UInt8MultiArray
    from lbot_arm_interfaces.srv import ForwardKinematics, MoveJP, MoveL, SetEnable
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Missing ROS/LBot Python interfaces. Source /opt/ros/jazzy/setup.bash "
        "and ~/yizhibei/lbot_ws/install/setup.bash before running this script."
    ) from exc


class MoveAboveNutNode(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("move_ee_above_nut_top")
        self.args = args
        self.latest_pose: PoseStamped | None = None
        self.latest_joint_state: JointState | None = None

        self.create_subscription(PoseStamped, args.ee_pose_topic, self._on_pose, 10)
        self.create_subscription(JointState, args.joint_state_topic, self._on_joint_state, 10)

        self.enable_client = self.create_client(SetEnable, args.enable_service)
        self.move_pose_client = self.create_client(MoveJP, args.move_pose_service)
        self.move_linear_client = self.create_client(MoveL, args.move_linear_service)
        self.fk_client = self.create_client(ForwardKinematics, args.fk_service)
        self.hand_speed_pub = None
        self.hand_force_pub = None
        self.hand_joint_pub = None
        if args.close_hand:
            self.hand_speed_pub = self.create_publisher(UInt8MultiArray, args.hand_speed_topic, 10)
            self.hand_force_pub = self.create_publisher(UInt8MultiArray, args.hand_force_topic, 10)
            self.hand_joint_pub = self.create_publisher(UInt8MultiArray, args.hand_joint_topic, 10)

    def _on_pose(self, msg: PoseStamped) -> None:
        self.latest_pose = msg

    def _on_joint_state(self, msg: JointState) -> None:
        self.latest_joint_state = msg

    def wait_for_pose(self, timeout_sec: float) -> PoseStamped:
        deadline = None if timeout_sec <= 0 else time.monotonic() + timeout_sec
        while rclpy.ok() and (deadline is None or time.monotonic() < deadline):
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.latest_pose is not None:
                return self.latest_pose
        raise RuntimeError("Timed out waiting for current arm pose.")

    def wait_until_at_position(self, target: np.ndarray, label: str, timeout_sec: float) -> None:
        deadline = None if timeout_sec <= 0 else time.monotonic() + timeout_sec
        last_report = -math.inf
        best_error = math.inf
        while rclpy.ok() and (deadline is None or time.monotonic() < deadline):
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.latest_pose is None:
                continue

            current = pose_position(self.latest_pose)
            error = float(np.linalg.norm(current - target))
            best_error = min(best_error, error)
            if error <= self.args.target_tolerance:
                print(f"{label} reached: pose error {error * 1000.0:.1f} mm")
                return

            now = time.monotonic()
            if now - last_report >= self.args.arrival_report_interval:
                print(
                    f"Waiting for {label}: current error {error * 1000.0:.1f} mm "
                    f"(target tolerance {self.args.target_tolerance * 1000.0:.1f} mm)"
                )
                last_report = now

        raise RuntimeError(
            f"Timed out waiting for {label} to reach target. "
            f"Best pose error was {best_error * 1000.0:.1f} mm"
        )

    def wait_for_joint_state(self, timeout_sec: float) -> JointState:
        deadline = None if timeout_sec <= 0 else time.monotonic() + timeout_sec
        while rclpy.ok() and (deadline is None or time.monotonic() < deadline):
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.latest_joint_state is not None:
                return self.latest_joint_state
        raise RuntimeError("Timed out waiting for current arm joint state.")

    def wait_for_services(self, timeout_sec: float) -> None:
        services = [
            (self.enable_client, self.args.enable_service),
        ]
        if self.args.rpy_source == "fk":
            services.append((self.fk_client, self.args.fk_service))
        if self.args.motion == "pose":
            services.append((self.move_pose_client, self.args.move_pose_service))
        services.append((self.move_linear_client, self.args.move_linear_service))

        for client, name in services:
            if not client.wait_for_service(timeout_sec=timeout_arg(timeout_sec)):
                raise RuntimeError(f"Service unavailable: {name}")

    def set_enable(self, enable: bool, timeout_sec: float) -> None:
        request = SetEnable.Request()
        request.enable = bool(enable)
        future = self.enable_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout_arg(timeout_sec))
        if not future.done() or future.result() is None:
            raise RuntimeError(f"set_enable({enable}) timed out")
        if not future.result().success:
            raise RuntimeError(f"set_enable({enable}) was rejected")

    def get_forward_kinematics(
        self, joints: list[float], timeout_sec: float
    ) -> tuple[np.ndarray, tuple[float, float, float]]:
        request = ForwardKinematics.Request()
        request.joints = [float(value) for value in joints]
        future = self.fk_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout_arg(timeout_sec))
        if not future.done() or future.result() is None:
            raise RuntimeError("forward_kinematics timed out")
        response = future.result()
        if not response.success:
            raise RuntimeError("forward_kinematics was rejected by the controller")

        position = np.array(
            [response.position.x, response.position.y, response.position.z],
            dtype=np.float64,
        )
        euler = (
            float(response.euler.x),
            float(response.euler.y),
            float(response.euler.z),
        )
        return position, euler

    def move(
        self,
        position: np.ndarray,
        euler: tuple[float, float, float],
        timeout_sec: float,
        motion: str | None = None,
    ) -> str:
        request: MoveJP.Request | MoveL.Request
        client: Any
        motion = motion or self.args.motion
        if motion == "pose":
            request = MoveJP.Request()
            client = self.move_pose_client
        else:
            request = MoveL.Request()
            client = self.move_linear_client

        request.position.x, request.position.y, request.position.z = (float(v) for v in position)
        request.euler.x, request.euler.y, request.euler.z = (float(v) for v in euler)
        request.speed = float(self.args.speed)
        request.acce = float(self.args.accel)
        request.block = True

        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout_arg(timeout_sec))
        if not future.done() or future.result() is None:
            return "timeout"
        return "success" if future.result().success else "rejected"

    def close_hand(self) -> None:
        if self.hand_speed_pub is None or self.hand_force_pub is None or self.hand_joint_pub is None:
            raise RuntimeError("Hand publishers are not initialized.")
        self._publish_hand(self.hand_speed_pub, self.args.hand_speed_value, "hand speed")
        self._publish_hand(self.hand_force_pub, self.args.hand_force_value, "hand force")
        grasp_pose = (
            self.args.hand_grasp_pose
            if self.args.hand_grasp_pose is not None
            else [self.args.grasp_value] * 6
        )
        self._publish_hand(self.hand_joint_pub, grasp_pose, "hand grasp")
        if self.args.hand_action_delay > 0:
            print(f"Waiting {self.args.hand_action_delay:.1f}s after hand grasp.")
            time.sleep(self.args.hand_action_delay)

    def _publish_hand(self, publisher, value: int | list[int], label: str) -> None:
        msg = UInt8MultiArray()
        msg.data = [int(item) for item in value] if isinstance(value, list) else [int(value)] * 6
        for _ in range(self.args.hand_repeat):
            publisher.publish(msg)
            rclpy.spin_once(self, timeout_sec=0.05)
            time.sleep(self.args.hand_publish_interval)
        print(f"Published {label}: {msg.data}")


def latest_result_path(root: Path) -> Path:
    candidates = sorted(root.glob("dark_nut_*/result.json"), key=lambda path: path.parent.name)
    usable = []
    for path in candidates:
        try:
            read_detection_top(path)
        except (OSError, ValueError, json.JSONDecodeError, TypeError, KeyError):
            continue
        usable.append(path)
    if not usable:
        raise SystemExit(f"No usable detection result found under {root}")
    return usable[-1]


def timeout_arg(timeout_sec: float) -> float | None:
    return None if timeout_sec <= 0 else timeout_sec


def read_detection_top(path: Path) -> np.ndarray:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if data.get("status") != "ok":
        raise ValueError(f"{path}: detection status is not ok")

    aggregate = data.get("aggregate", {})
    position = aggregate.get("position_base_median_m")
    if position is None:
        representative = data.get("representative_frame", {})
        position = representative.get("position_base_m")
    if position is None:
        raise ValueError(f"{path}: no base-frame nut top position")

    point = np.asarray(position, dtype=np.float64)
    if point.shape != (3,) or not np.all(np.isfinite(point)):
        raise ValueError(f"{path}: invalid base-frame nut top position")
    return point


def pose_position(msg: PoseStamped) -> np.ndarray:
    return np.array(
        [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z],
        dtype=np.float64,
    )


def pose_quat_xyzw(msg: PoseStamped) -> np.ndarray:
    return np.array(
        [
            msg.pose.orientation.x,
            msg.pose.orientation.y,
            msg.pose.orientation.z,
            msg.pose.orientation.w,
        ],
        dtype=np.float64,
    )


def quat_to_euler_xyz(quat: np.ndarray) -> tuple[float, float, float]:
    norm = float(np.linalg.norm(quat))
    if norm <= 0 or not np.isfinite(norm):
        raise ValueError("Current pose has an invalid orientation quaternion.")
    x, y, z, w = (float(value) for value in quat / norm)
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sin_pitch = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sin_pitch) if abs(sin_pitch) >= 1.0 else math.asin(sin_pitch)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return (roll, pitch, yaw)


def validate_args(args: argparse.Namespace) -> None:
    if args.above is not None and (args.above <= 0 or args.above > 0.30):
        raise SystemExit("--above must be in (0, 0.30] meters.")
    if args.approach_height <= 0 or args.approach_height > 0.30:
        raise SystemExit("--approach-height must be in (0, 0.30] meters.")
    if args.speed <= 0 or args.accel <= 0:
        raise SystemExit("--speed and --accel must be positive.")
    for name in ("move_timeout", "service_timeout", "pose_timeout"):
        value = getattr(args, name)
        if not np.isfinite(value):
            raise SystemExit(f"--{name.replace('_', '-')} must be finite. Use 0 to wait forever.")
    if args.max_fk_pose_error_mm < 0:
        raise SystemExit("--max-fk-pose-error-mm must be non-negative.")
    if args.max_move_distance <= 0:
        raise SystemExit("--max-move-distance must be positive.")
    if not np.isfinite(args.min_final_z):
        raise SystemExit("--min-final-z must be finite.")
    if args.bias.shape != (3,) or not np.all(np.isfinite(args.bias)):
        raise SystemExit("--bias must be a finite x,y,z vector.")
    for name in ("hand_speed_value", "hand_force_value", "grasp_value"):
        value = getattr(args, name)
        if not 0 <= value <= 255:
            raise SystemExit(f"--{name.replace('_', '-')} must be in [0, 255].")
    if args.hand_repeat < 1:
        raise SystemExit("--hand-repeat must be at least 1.")
    if args.hand_publish_interval < 0:
        raise SystemExit("--hand-publish-interval must be non-negative.")
    if args.hand_action_delay < 0:
        raise SystemExit("--hand-action-delay must be non-negative.")
    if args.target_tolerance <= 0:
        raise SystemExit("--target-tolerance must be positive.")
    if args.arrival_timeout < 0:
        raise SystemExit("--arrival-timeout must be non-negative.")
    if args.arrival_report_interval <= 0:
        raise SystemExit("--arrival-report-interval must be positive.")


def format_vector(values: np.ndarray | tuple[float, float, float]) -> str:
    return "[" + ", ".join(f"{float(value):.6f}" for value in values) + "]"


def parse_vector(text: str) -> np.ndarray:
    try:
        values = np.asarray([float(value.strip()) for value in text.split(",")], dtype=np.float64)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected a comma-separated x,y,z vector.") from exc
    if values.shape != (3,) or not np.all(np.isfinite(values)):
        raise argparse.ArgumentTypeError("Expected exactly three finite values: x,y,z.")
    return values


def parse_euler(text: str) -> tuple[float, float, float]:
    values = parse_vector(text)
    return (float(values[0]), float(values[1]), float(values[2]))


def parse_u8_list(text: str) -> list[int]:
    try:
        values = [int(value.strip()) for value in text.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated integers.") from exc
    if len(values) != 6:
        raise argparse.ArgumentTypeError("Expected exactly six values.")
    if any(value < 0 or value > 255 for value in values):
        raise argparse.ArgumentTypeError("All values must be in [0, 255].")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "result",
        nargs="?",
        type=Path,
        help="Detection result.json. Defaults to the latest usable result under --detection-root.",
    )
    parser.add_argument("--detection-root", type=Path, default=Path("detection_data"))
    parser.add_argument(
        "--bias",
        type=parse_vector,
        default=DEFAULT_TOP_TO_EE_BIAS_M.copy(),
        help=(
            "XYZ bias from detected nut top to target EE pose in base frame, meters. "
            "Default is calibrated from detected [0.467780,-0.098702,-0.417596] "
            "to actual [0.419,-0.109,-0.318], then lowered by 0.02 m."
        ),
    )
    parser.add_argument(
        "--above",
        type=float,
        default=None,
        help="Override --bias and target straight above detected top by this many meters.",
    )
    parser.add_argument("--ee-pose-topic", default="/robot1/right_arm/pose_states")
    parser.add_argument("--joint-state-topic", default="/robot1/right_arm/joint_states")
    parser.add_argument("--enable-service", default="/robot1/right_arm/set_enable")
    parser.add_argument("--move-pose-service", default="/robot1/right_arm/move_pose")
    parser.add_argument("--move-linear-service", default="/robot1/right_arm/move_linear")
    parser.add_argument("--fk-service", default="/robot1/right_arm/forward_kinematics")
    parser.add_argument(
        "--motion",
        choices=("pose", "linear"),
        default="linear",
        help="Motion service for the first approach stage. Final descent always uses move_linear.",
    )
    parser.add_argument(
        "--approach-height",
        type=float,
        default=0.04,
        help="Height above the final calibrated target for the first stage, meters.",
    )
    parser.add_argument(
        "--rpy-source",
        choices=("pose", "fk", "fallback"),
        default="pose",
        help="Source for preserved RPY. Default converts pose_states quaternion to XYZ Euler.",
    )
    parser.add_argument(
        "--fallback-rpy",
        type=parse_euler,
        default=(-0.865, -0.066, 1.728),
        help="Fallback XYZ Euler in radians, used only with --rpy-source fallback.",
    )
    parser.add_argument("--speed", type=float, default=0.005, help="Motion speed in m/s; default 0.005.")
    parser.add_argument("--accel", type=float, default=0.005, help="Motion acceleration; default 0.005.")
    parser.add_argument("--pose-timeout", type=float, default=0.0, help="Seconds to wait for pose; 0 waits forever.")
    parser.add_argument("--service-timeout", type=float, default=0.0, help="Seconds to wait for services; 0 waits forever.")
    parser.add_argument("--move-timeout", type=float, default=0.0, help="Seconds to wait for each move; 0 waits forever.")
    parser.add_argument("--arrival-timeout", type=float, default=0.0, help="Seconds to wait for actual pose arrival; 0 waits forever.")
    parser.add_argument("--target-tolerance", type=float, default=0.005, help="Meters of pose error allowed before the next stage.")
    parser.add_argument("--arrival-report-interval", type=float, default=1.0)
    parser.add_argument("--max-fk-pose-error-mm", type=float, default=5.0)
    parser.add_argument(
        "--max-move-distance",
        type=float,
        default=0.50,
        help="Abort if current EE to target distance exceeds this many meters.",
    )
    parser.add_argument(
        "--min-final-z",
        type=float,
        default=-0.344,
        help="Clamp final target z to this minimum base-frame height in meters.",
    )
    parser.add_argument("--close-hand", action="store_true", help="Close the right L6 hand after final descent.")
    parser.add_argument(
        "--exit-after-close",
        action="store_true",
        help="Exit after the final descent and optional hand close instead of waiting for Ctrl+C.",
    )
    parser.add_argument("--hand-speed-topic", default="/robot1/right_hand/set_l6_speed")
    parser.add_argument("--hand-force-topic", default="/robot1/right_hand/set_l6_force")
    parser.add_argument("--hand-joint-topic", default="/robot1/right_hand/set_l6_joint")
    parser.add_argument("--hand-speed-value", type=int, default=50)
    parser.add_argument("--hand-force-value", type=int, default=50)
    parser.add_argument("--grasp-value", type=int, default=120)
    parser.add_argument(
        "--hand-grasp-pose",
        type=parse_u8_list,
        default=None,
        help="Optional six-value L6 close pose, e.g. 0,50,0,0,0,0.",
    )
    parser.add_argument("--hand-repeat", type=int, default=3)
    parser.add_argument("--hand-publish-interval", type=float, default=0.1)
    parser.add_argument("--hand-action-delay", type=float, default=10.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validate_args(args)

    result_path = args.result if args.result is not None else latest_result_path(args.detection_root)
    nut_top_base = read_detection_top(result_path)
    bias = np.array([0.0, 0.0, args.above], dtype=np.float64) if args.above is not None else args.bias
    requested_final_target = nut_top_base + bias
    final_target = requested_final_target.copy()
    if final_target[2] < args.min_final_z:
        final_target[2] = args.min_final_z
    approach_target = final_target + np.array([0.0, 0.0, args.approach_height], dtype=np.float64)

    rclpy.init()
    node = MoveAboveNutNode(args)
    enabled = False
    disable_requested = False
    try:
        node.wait_for_services(args.service_timeout)
        print(f"Using detection: {result_path}")
        print(f"Nut top xyz [m]: {format_vector(nut_top_base)}")
        print(f"XYZ bias    [m]: {format_vector(bias)}")
        if final_target[2] != requested_final_target[2]:
            print(
                f"Final z clamped from {requested_final_target[2]:.6f} "
                f"to {final_target[2]:.6f} m by --min-final-z"
            )
        print(f"Approach +Z [m]: {args.approach_height:.6f}")
        print(f"Approach xyz[m]: {format_vector(approach_target)}")
        print(f"Final xyz   [m]: {format_vector(final_target)}")

        node.set_enable(True, args.service_timeout)
        enabled = True
        print("Arm enabled.")

        current_pose = node.wait_for_pose(args.pose_timeout)
        current_pose_xyz = pose_position(current_pose)

        rpy_source = args.rpy_source
        if args.rpy_source == "fk":
            joint_state = node.wait_for_joint_state(args.pose_timeout)
            fk_xyz, sdk_euler = node.get_forward_kinematics(
                list(joint_state.position), args.service_timeout
            )
            fk_pose_error = float(np.linalg.norm(fk_xyz - current_pose_xyz))
            if fk_pose_error > args.max_fk_pose_error_mm / 1000.0:
                raise RuntimeError(
                    f"FK and pose_states differ by {fk_pose_error * 1000.0:.1f} mm; no motion sent"
                )
        elif args.rpy_source == "fallback":
            sdk_euler = args.fallback_rpy
            fk_pose_error = None
        else:
            sdk_euler = quat_to_euler_xyz(pose_quat_xyzw(current_pose))
            fk_pose_error = None

        approach_delta = approach_target - current_pose_xyz
        final_delta = final_target - approach_target
        approach_distance = float(np.linalg.norm(approach_delta))
        descent_distance = float(np.linalg.norm(final_delta))
        print(f"Current xyz [m]: {format_vector(current_pose_xyz)}")
        print(f"RPY source: {rpy_source}")
        print(f"Keep RPY   [rad]: {format_vector(sdk_euler)}")
        print(f"Stage 1 delta [m]: {format_vector(approach_delta)}")
        print(f"Stage 2 delta [m]: {format_vector(final_delta)}")
        print(f"Stage 1 distance: {approach_distance * 1000.0:.1f} mm")
        print(f"Stage 2 vertical descent: {descent_distance * 1000.0:.1f} mm")
        if fk_pose_error is not None:
            print(f"FK-pose error: {fk_pose_error * 1000.0:.2f} mm")

        if approach_distance > args.max_move_distance:
            raise RuntimeError(
                f"Approach target is {approach_distance:.3f} m away, exceeding "
                "--max-move-distance; no motion sent"
            )
        if descent_distance > args.max_move_distance:
            raise RuntimeError(
                f"Vertical descent is {descent_distance:.3f} m, exceeding --max-move-distance; no motion sent"
            )

        print(f"Stage 1/2: {args.motion} move to approach pose above the nut")
        status = node.move(approach_target, sdk_euler, args.move_timeout, motion=args.motion)
        if status == "timeout":
            raise RuntimeError("Stage 1 timed out. The robot may still be moving; inspect before retrying.")
        if status != "success":
            raise RuntimeError("Stage 1 was rejected by the controller.")
        node.wait_until_at_position(approach_target, "Stage 1 approach target", args.arrival_timeout)

        print("Stage 2/2: vertical move_linear descent to final calibrated target")
        status = node.move(final_target, sdk_euler, args.move_timeout, motion="linear")
        if status == "timeout":
            raise RuntimeError("Stage 2 timed out. The robot may still be moving; inspect before retrying.")
        if status != "success":
            raise RuntimeError("Stage 2 was rejected by the controller.")
        node.wait_until_at_position(final_target, "Stage 2 final target", args.arrival_timeout)

        if args.close_hand:
            print("Closing right L6 hand.")
            node.close_hand()

        if args.exit_after_close:
            print("Two-stage move completed. Exiting; arm remains enabled.")
            return

        print("Two-stage move completed. Program will keep the arm enabled.")
        print("Press Ctrl+C to disable the arm and exit.")
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.5)
    except KeyboardInterrupt:
        print("\nCtrl+C received.")
        disable_requested = True
    finally:
        if enabled and disable_requested:
            try:
                print("Disabling arm...")
                node.set_enable(False, args.service_timeout)
                print("Arm disabled.")
            except Exception as exc:  # pragma: no cover
                print(f"WARNING: failed to disable arm: {exc}")
        elif enabled:
            print("Program exited without Ctrl+C; arm remains enabled by request.")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.default_int_handler)
    main()
