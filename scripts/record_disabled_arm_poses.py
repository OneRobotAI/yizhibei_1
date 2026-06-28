#!/usr/bin/env python3
"""Record arm poses while the arm is disabled and manually moved.

Press Ctrl+C to save the buffered samples and exit.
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
    from geometry_msgs.msg import PoseStamped
    from lbot_arm_interfaces.srv import SetEnable
    from rclpy.node import Node
    from sensor_msgs.msg import JointState

    ROS_IMPORT_ERROR: ImportError | None = None
except ImportError as exc:  # pragma: no cover
    rclpy = None
    Node = object
    PoseStamped = Any
    JointState = Any
    SetEnable = None
    ROS_IMPORT_ERROR = exc


class DisabledArmPoseRecorder(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("disabled_arm_pose_recorder")
        self.args = args
        self.latest_pose: PoseStamped | None = None
        self.latest_joint_state: JointState | None = None
        self.samples: list[dict[str, Any]] = []
        self.start_time_monotonic = time.monotonic()
        self.start_time_wall = time.time()
        self.last_record_time = -math.inf
        self.last_record_xyz: tuple[float, float, float] | None = None
        self.last_pose_stamp: tuple[int, int] | None = None
        self.last_status_time = self.start_time_monotonic

        self.create_subscription(PoseStamped, args.pose_topic, self._on_pose, 10)
        self.create_subscription(JointState, args.joint_state_topic, self._on_joint_state, 10)
        self.enable_client = self.create_client(SetEnable, args.enable_service)

    def _on_pose(self, msg: PoseStamped) -> None:
        self.latest_pose = msg

    def _on_joint_state(self, msg: JointState) -> None:
        self.latest_joint_state = msg

    def wait_until_ready(self) -> None:
        if not self.args.no_disable and not self.enable_client.wait_for_service(
            timeout_sec=self.args.service_timeout
        ):
            raise RuntimeError(f"Service unavailable: {self.args.enable_service}")
        self.wait_for_pose("initial pose")

    def wait_for_pose(self, reason: str) -> PoseStamped:
        deadline = time.monotonic() + self.args.pose_timeout
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.latest_pose is not None:
                return self.latest_pose
        raise RuntimeError(f"Timed out waiting for {reason} from {self.args.pose_topic}")

    def disable_arm(self) -> None:
        request = SetEnable.Request()
        request.enable = False
        future = self.enable_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=self.args.service_timeout)
        if not future.done() or future.result() is None:
            raise RuntimeError("set_enable(false) timed out")
        if not future.result().success:
            raise RuntimeError("set_enable(false) was rejected")

    def maybe_record(self) -> None:
        pose = self.latest_pose
        if pose is None:
            return

        stamp = (int(pose.header.stamp.sec), int(pose.header.stamp.nanosec))
        if stamp == self.last_pose_stamp:
            return

        now = time.monotonic()
        if self.args.rate_hz > 0.0 and now - self.last_record_time < 1.0 / self.args.rate_hz:
            return

        xyz = pose_xyz(pose)
        if (
            self.last_record_xyz is not None
            and self.args.min_translation > 0.0
            and distance(xyz, self.last_record_xyz) < self.args.min_translation
        ):
            self.last_pose_stamp = stamp
            return

        sample = pose_sample(
            index=len(self.samples),
            pose=pose,
            joint_state=self.latest_joint_state,
            elapsed_sec=now - self.start_time_monotonic,
            wall_time_sec=time.time(),
        )
        self.samples.append(sample)
        self.last_record_time = now
        self.last_record_xyz = xyz
        self.last_pose_stamp = stamp

    def print_status(self) -> None:
        now = time.monotonic()
        if now - self.last_status_time < self.args.status_period:
            return
        self.last_status_time = now
        if self.latest_pose is None:
            print(f"samples={len(self.samples)} waiting for pose...")
            return
        x, y, z = pose_xyz(self.latest_pose)
        print(
            f"samples={len(self.samples)} "
            f"xyz=({x:+.4f}, {y:+.4f}, {z:+.4f}) m "
            "Ctrl+C to save"
        )

    def save(self, output_dir: Path) -> tuple[Path, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / "poses.json"
        jsonl_path = output_dir / "poses.jsonl"
        metadata = {
            "created_time": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
            "start_time_unix_sec": self.start_time_wall,
            "end_time_unix_sec": time.time(),
            "duration_sec": time.monotonic() - self.start_time_monotonic,
            "sample_count": len(self.samples),
            "namespace": self.args.namespace,
            "arm": self.args.arm,
            "topics": {
                "pose": self.args.pose_topic,
                "joint_state": self.args.joint_state_topic,
            },
            "services": {
                "enable": self.args.enable_service,
            },
            "recording": {
                "disabled_on_start": not self.args.no_disable,
                "rate_hz": self.args.rate_hz,
                "min_translation_m": self.args.min_translation,
            },
        }

        tmp_json = json_path.with_suffix(".json.tmp")
        with tmp_json.open("w", encoding="utf-8") as file:
            json.dump({"metadata": metadata, "samples": self.samples}, file, ensure_ascii=False, indent=2)
            file.write("\n")
        tmp_json.replace(json_path)

        tmp_jsonl = jsonl_path.with_suffix(".jsonl.tmp")
        with tmp_jsonl.open("w", encoding="utf-8") as file:
            file.write(json.dumps({"metadata": metadata}, ensure_ascii=False) + "\n")
            for sample in self.samples:
                file.write(json.dumps(sample, ensure_ascii=False) + "\n")
        tmp_jsonl.replace(jsonl_path)
        return json_path, jsonl_path


def pose_xyz(pose: PoseStamped) -> tuple[float, float, float]:
    p = pose.pose.position
    return float(p.x), float(p.y), float(p.z)


def distance(left: tuple[float, float, float], right: tuple[float, float, float]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right)))


def pose_sample(
    index: int,
    pose: PoseStamped,
    joint_state: JointState | None,
    elapsed_sec: float,
    wall_time_sec: float,
) -> dict[str, Any]:
    p = pose.pose.position
    q = pose.pose.orientation
    sample: dict[str, Any] = {
        "index": index,
        "elapsed_sec": float(elapsed_sec),
        "wall_time_unix_sec": float(wall_time_sec),
        "pose_header": {
            "stamp": {
                "sec": int(pose.header.stamp.sec),
                "nanosec": int(pose.header.stamp.nanosec),
            },
            "frame_id": pose.header.frame_id,
        },
        "position_m": [float(p.x), float(p.y), float(p.z)],
        "orientation_xyzw": [float(q.x), float(q.y), float(q.z), float(q.w)],
        "rpy_xyz_rad": list(quat_xyzw_to_euler_xyz(q.x, q.y, q.z, q.w)),
    }
    if joint_state is not None:
        sample["joint_state"] = {
            "stamp": {
                "sec": int(joint_state.header.stamp.sec),
                "nanosec": int(joint_state.header.stamp.nanosec),
            },
            "frame_id": joint_state.header.frame_id,
            "name": list(joint_state.name),
            "position": [float(value) for value in joint_state.position],
            "velocity": [float(value) for value in joint_state.velocity],
            "effort": [float(value) for value in joint_state.effort],
        }
    return sample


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


def make_arm_paths(namespace: str, arm: str) -> dict[str, str]:
    ns = namespace.strip("/")
    prefix = f"/{ns}/{arm}" if ns else f"/{arm}"
    return {
        "pose_topic": f"{prefix}/pose_states",
        "joint_state_topic": f"{prefix}/joint_states",
        "enable_service": f"{prefix}/set_enable",
    }


def default_output_dir(root: Path) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return root / f"disabled_arm_poses_{stamp}"


def parse_args() -> argparse.Namespace:
    defaults = make_arm_paths("robot1", "right_arm")
    parser = argparse.ArgumentParser(
        description="Disable one LBOT arm, record manually moved poses, and save on Ctrl+C."
    )
    parser.add_argument("--namespace", default="robot1", help="ROS namespace, default: robot1.")
    parser.add_argument(
        "--arm", choices=["left_arm", "right_arm"], default="right_arm", help="Arm to record."
    )
    parser.add_argument("--pose-topic", default=defaults["pose_topic"])
    parser.add_argument("--joint-state-topic", default=defaults["joint_state_topic"])
    parser.add_argument("--enable-service", default=defaults["enable_service"])
    parser.add_argument("--output-root", type=Path, default=Path("calibration_data"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to calibration_data/disabled_arm_poses_<timestamp>.",
    )
    parser.add_argument("--rate-hz", type=float, default=10.0, help="Maximum record rate.")
    parser.add_argument(
        "--min-translation",
        type=float,
        default=0.0,
        help="Only record when EE moved at least this many meters since the previous sample.",
    )
    parser.add_argument("--service-timeout", type=float, default=5.0)
    parser.add_argument("--pose-timeout", type=float, default=10.0)
    parser.add_argument("--status-period", type=float, default=1.0)
    parser.add_argument(
        "--no-disable",
        action="store_true",
        help="Do not call set_enable(false); only record the current pose stream.",
    )
    args = parser.parse_args()

    derived = make_arm_paths(args.namespace, args.arm)
    for name, value in derived.items():
        if getattr(args, name) == defaults[name]:
            setattr(args, name, value)

    if args.rate_hz < 0.0:
        raise SystemExit("--rate-hz must be non-negative; use 0 to record every new pose.")
    if args.min_translation < 0.0:
        raise SystemExit("--min-translation must be non-negative.")
    if args.status_period <= 0.0:
        raise SystemExit("--status-period must be positive.")
    return args


def main() -> None:
    if ROS_IMPORT_ERROR is not None:
        raise SystemExit(
            "ROS2/lbot imports failed. Run with the system ROS Python after sourcing lbot_ws:\n"
            "  conda deactivate\n"
            "  source /opt/ros/jazzy/setup.bash\n"
            "  source /home/zach/yizhibei/lbot_ws/install/setup.bash\n"
            "  /usr/bin/python3 scripts/record_disabled_arm_poses.py\n"
            f"Import error: {ROS_IMPORT_ERROR}"
        )

    args = parse_args()
    output_dir = args.output_dir if args.output_dir is not None else default_output_dir(args.output_root)

    rclpy.init()
    node = DisabledArmPoseRecorder(args)
    try:
        print("Waiting for pose stream and set_enable service...")
        node.wait_until_ready()
        if args.no_disable:
            print("Recording without changing arm enable state.")
        else:
            print("Disabling arm with set_enable(false)...")
            node.disable_arm()
            print("Arm disabled. You can now manually move it.")
        print(f"Recording to memory at up to {args.rate_hz:g} Hz.")
        print(f"Output will be saved under: {output_dir}")
        print("Press Ctrl+C to save and exit.")

        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.02)
            node.maybe_record()
            node.print_status()
    except KeyboardInterrupt:
        print("\nCtrl+C received, saving...")
    finally:
        json_path, jsonl_path = node.save(output_dir)
        print(f"Saved {len(node.samples)} samples:")
        print(f"  {json_path}")
        print(f"  {jsonl_path}")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.default_int_handler)
    main()
