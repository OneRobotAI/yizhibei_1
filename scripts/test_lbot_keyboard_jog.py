#!/usr/bin/env python3
"""Keyboard jog test for an LBOT arm over ROS2 services.

The script powers/enables one arm, then moves the end effector in base-frame
XYZ with small blocking MoveL commands while keeping the current orientation.
"""

from __future__ import annotations

import argparse
import math
import select
import sys
import termios
import time
import tty
from typing import Any

try:
    import rclpy
    from geometry_msgs.msg import PoseStamped, Vector3
    from lbot_arm_interfaces.srv import ForwardKinematics, MoveL, SetEmergency, SetEnable
    from rclpy.node import Node
    from sensor_msgs.msg import JointState

    ROS_IMPORT_ERROR: ImportError | None = None
except ImportError as exc:  # pragma: no cover
    rclpy = None
    Node = object
    PoseStamped = Any
    JointState = Any
    Vector3 = Any
    ForwardKinematics = MoveL = SetEmergency = SetEnable = None
    ROS_IMPORT_ERROR = exc


KEY_BINDINGS = {
    "w": ("x", +1.0),
    "s": ("x", -1.0),
    "a": ("y", +1.0),
    "d": ("y", -1.0),
    "r": ("z", +1.0),
    "f": ("z", -1.0),
    "\x1b[A": ("x", +1.0),  # Up arrow
    "\x1b[B": ("x", -1.0),  # Down arrow
    "\x1b[D": ("y", +1.0),  # Left arrow
    "\x1b[C": ("y", -1.0),  # Right arrow
    "\x1b[5~": ("z", +1.0),  # Page up
    "\x1b[6~": ("z", -1.0),  # Page down
}


class TerminalKeyReader:
    def __enter__(self) -> "TerminalKeyReader":
        if not sys.stdin.isatty():
            raise RuntimeError("Keyboard jog requires an interactive terminal.")
        self._fd = sys.stdin.fileno()
        self._old_attrs = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_attrs)

    def read_key(self) -> str | None:
        ready, _, _ = select.select([sys.stdin], [], [], 0.0)
        if not ready:
            return None
        key = sys.stdin.read(1)
        if key != "\x1b":
            return key

        # Collect the rest of a terminal escape sequence when arrow keys are used.
        deadline = time.monotonic() + 0.02
        while time.monotonic() < deadline:
            ready, _, _ = select.select([sys.stdin], [], [], max(0.0, deadline - time.monotonic()))
            if not ready:
                break
            key += sys.stdin.read(1)
        return key


class LbotKeyboardJogNode(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("lbot_keyboard_jog_test")
        self.args = args
        self.latest_pose: PoseStamped | None = None
        self.latest_joint_state: JointState | None = None

        self.create_subscription(PoseStamped, args.pose_topic, self._on_pose, 10)
        self.create_subscription(JointState, args.joint_state_topic, self._on_joint_state, 10)

        self.enable_client = self.create_client(SetEnable, args.enable_service)
        self.emergency_client = self.create_client(SetEmergency, args.emergency_service)
        self.move_linear_client = self.create_client(MoveL, args.move_linear_service)
        self.fk_client = self.create_client(ForwardKinematics, args.fk_service)

    def _on_pose(self, msg: PoseStamped) -> None:
        self.latest_pose = msg

    def _on_joint_state(self, msg: JointState) -> None:
        self.latest_joint_state = msg

    def wait_until_ready(self) -> None:
        for name, client in [
            (self.args.enable_service, self.enable_client),
            (self.args.emergency_service, self.emergency_client),
            (self.args.move_linear_service, self.move_linear_client),
            (self.args.fk_service, self.fk_client),
        ]:
            if not client.wait_for_service(timeout_sec=self.args.service_timeout):
                raise RuntimeError(f"Service unavailable: {name}")
        self.wait_for_pose("initial pose")

    def wait_for_pose(self, reason: str) -> PoseStamped:
        deadline = time.monotonic() + self.args.pose_timeout
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.latest_pose is not None:
                return self.latest_pose
        raise RuntimeError(f"Timed out waiting for {reason} from {self.args.pose_topic}")

    def power_on(self) -> None:
        self.call_bool_service(
            self.emergency_client,
            SetEmergency.Request(emergency=False),
            "clear emergency stop",
            required=not self.args.ignore_power_errors,
        )
        self.call_bool_service(
            self.enable_client,
            SetEnable.Request(enable=True),
            "enable arm",
            required=not self.args.ignore_power_errors,
        )

    def call_bool_service(self, client, request, label: str, required: bool = True) -> bool:
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=self.args.service_timeout)
        ok = bool(future.done() and future.result() is not None and future.result().success)
        if ok:
            print(f"[ok] {label}")
            return True
        message = f"[fail] {label}"
        if required:
            raise RuntimeError(message)
        print(message)
        return False

    def current_position(self) -> list[float]:
        pose = self.wait_for_pose("current pose")
        p = pose.pose.position
        return [float(p.x), float(p.y), float(p.z)]

    def current_euler(self) -> list[float]:
        if self.latest_joint_state is not None:
            joints = [float(value) for value in self.latest_joint_state.position[:7]]
            if len(joints) == 7:
                euler = self.forward_kinematics_euler(joints)
                if euler is not None:
                    return euler

        pose = self.wait_for_pose("current orientation")
        q = pose.pose.orientation
        return list(quat_xyzw_to_euler_xyz(q.x, q.y, q.z, q.w))

    def forward_kinematics_euler(self, joints: list[float]) -> list[float] | None:
        request = ForwardKinematics.Request()
        request.joints = joints
        future = self.fk_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=self.args.service_timeout)
        if not future.done() or future.result() is None or not future.result().success:
            return None
        euler = future.result().euler
        return [float(euler.x), float(euler.y), float(euler.z)]

    def jog(self, axis: str, direction: float) -> bool:
        position = self.current_position()
        euler = self.current_euler()
        axis_index = {"x": 0, "y": 1, "z": 2}[axis]
        position[axis_index] += direction * self.args.step

        request = MoveL.Request()
        request.position = Vector3(x=position[0], y=position[1], z=position[2])
        request.euler = Vector3(x=euler[0], y=euler[1], z=euler[2])
        request.speed = float(self.args.speed)
        request.acce = float(self.args.accel)
        request.block = True

        print(
            f"move {axis}{'+' if direction > 0 else '-'} "
            f"target xyz=({position[0]:+.4f}, {position[1]:+.4f}, {position[2]:+.4f})"
        )
        future = self.move_linear_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=self.args.move_timeout)
        if not future.done() or future.result() is None or not future.result().success:
            print("[fail] move_linear rejected or timed out")
            return False

        self.wait_for_settled_pose()
        self.print_current_pose("after move")
        return True

    def wait_for_settled_pose(self) -> None:
        deadline = time.monotonic() + self.args.pose_timeout
        while rclpy.ok() and time.monotonic() < deadline:
            before = pose_xyz(self.wait_for_pose("post-move pose"))
            time.sleep(self.args.settle_sec)
            rclpy.spin_once(self, timeout_sec=0.05)
            after = pose_xyz(self.wait_for_pose("post-move pose"))
            if distance(before, after) <= self.args.settle_tolerance:
                return

    def print_current_pose(self, label: str = "pose") -> None:
        pose = self.wait_for_pose(label)
        p = pose.pose.position
        q = pose.pose.orientation
        roll, pitch, yaw = quat_xyzw_to_euler_xyz(q.x, q.y, q.z, q.w)
        print(
            f"{label}: frame={pose.header.frame_id or '<empty>'} "
            f"xyz=({p.x:+.6f}, {p.y:+.6f}, {p.z:+.6f}) m "
            f"rpy=({roll:+.4f}, {pitch:+.4f}, {yaw:+.4f}) rad "
            f"quat=({q.x:+.4f}, {q.y:+.4f}, {q.z:+.4f}, {q.w:+.4f})"
        )


def pose_xyz(pose: PoseStamped) -> tuple[float, float, float]:
    p = pose.pose.position
    return float(p.x), float(p.y), float(p.z)


def distance(left: tuple[float, float, float], right: tuple[float, float, float]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right)))


def quat_xyzw_to_euler_xyz(x: float, y: float, z: float, w: float) -> tuple[float, float, float]:
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm == 0.0:
        return 0.0, 0.0, 0.0
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sin_pitch = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sin_pitch)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def print_help(step: float) -> None:
    print()
    print("Keyboard controls, base frame XYZ:")
    print(f"  w/s or up/down       X +/- step ({step:.3f} m)")
    print(f"  a/d or left/right    Y +/- step ({step:.3f} m)")
    print(f"  r/f or page up/down  Z +/- step ({step:.3f} m)")
    print("  p                    print current pose")
    print("  h                    show this help")
    print("  q or Ctrl-C          quit")
    print()


def make_arm_paths(namespace: str, arm: str) -> dict[str, str]:
    ns = namespace.strip("/")
    prefix = f"/{ns}/{arm}" if ns else f"/{arm}"
    return {
        "pose_topic": f"{prefix}/pose_states",
        "joint_state_topic": f"{prefix}/joint_states",
        "enable_service": f"{prefix}/set_enable",
        "emergency_service": f"{prefix}/set_emergency_stop",
        "move_linear_service": f"{prefix}/move_linear",
        "fk_service": f"{prefix}/forward_kinematics",
    }


def parse_args() -> argparse.Namespace:
    defaults = make_arm_paths("robot1", "right_arm")
    parser = argparse.ArgumentParser(
        description="Power on and keyboard-jog one LBOT arm in base-frame XYZ."
    )
    parser.add_argument("--namespace", default="robot1", help="ROS namespace, default: robot1.")
    parser.add_argument(
        "--arm", choices=["left_arm", "right_arm"], default="right_arm", help="Arm to jog."
    )
    parser.add_argument("--step", type=float, default=0.01, help="Jog step in meters.")
    parser.add_argument("--speed", type=float, default=0.05)
    parser.add_argument("--accel", type=float, default=0.05)
    parser.add_argument("--service-timeout", type=float, default=5.0)
    parser.add_argument("--pose-timeout", type=float, default=10.0)
    parser.add_argument("--move-timeout", type=float, default=30.0)
    parser.add_argument("--settle-sec", type=float, default=0.15)
    parser.add_argument("--settle-tolerance", type=float, default=0.0005)
    parser.add_argument(
        "--ignore-power-errors",
        action="store_true",
        help="Continue even if clear-emergency or enable service returns false.",
    )
    parser.add_argument("--pose-topic", default=defaults["pose_topic"])
    parser.add_argument("--joint-state-topic", default=defaults["joint_state_topic"])
    parser.add_argument("--enable-service", default=defaults["enable_service"])
    parser.add_argument("--emergency-service", default=defaults["emergency_service"])
    parser.add_argument("--move-linear-service", default=defaults["move_linear_service"])
    parser.add_argument("--fk-service", default=defaults["fk_service"])
    args = parser.parse_args()

    # If the user changed namespace/arm but left endpoint flags at their defaults,
    # derive the matching endpoint names.
    derived = make_arm_paths(args.namespace, args.arm)
    for name, value in derived.items():
        if getattr(args, name) == defaults[name]:
            setattr(args, name, value)

    if args.step <= 0.0:
        raise SystemExit("--step must be positive.")
    if args.speed <= 0.0 or args.accel <= 0.0:
        raise SystemExit("--speed and --accel must be positive.")
    return args


def main() -> None:
    if ROS_IMPORT_ERROR is not None:
        raise SystemExit(
            "ROS2/lbot imports failed. Run with the system ROS Python after sourcing lbot_ws:\n"
            "  conda deactivate\n"
            "  source /opt/ros/jazzy/setup.bash\n"
            "  source /home/zach/yizhibei/lbot_ws/install/setup.bash\n"
            "  /usr/bin/python3 scripts/test_lbot_keyboard_jog.py\n"
            f"Import error: {ROS_IMPORT_ERROR}"
        )

    args = parse_args()
    rclpy.init()
    node = LbotKeyboardJogNode(args)
    try:
        print("Waiting for LBOT services and current pose...")
        node.wait_until_ready()
        node.power_on()
        node.print_current_pose("initial pose")
        print_help(args.step)

        with TerminalKeyReader() as keys:
            while rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0.05)
                key = keys.read_key()
                if key is None:
                    continue
                if key in {"q", "\x03"}:
                    print("quit")
                    break
                if key == "h":
                    print_help(args.step)
                    continue
                if key == "p":
                    node.print_current_pose("current pose")
                    continue
                if key not in KEY_BINDINGS:
                    continue
                axis, direction = KEY_BINDINGS[key]
                node.jog(axis, direction)
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
