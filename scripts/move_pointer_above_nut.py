#!/usr/bin/env python3
"""Plan or execute a conservative pointer hover above a detected nut.

The pointer must be rigidly fixed relative to right_arm_ee. By default the pointer
axis is local -Z, matching the right O6 hand mounting in the supplied URDF.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

try:
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    from lbot_arm_interfaces.srv import ForwardKinematics, InverseKinematics, MoveJP, MoveL
    ROS_IMPORT_ERROR: ImportError | None = None
except ImportError as exc:  # pragma: no cover
    rclpy = None
    Node = object
    PoseStamped = Any
    JointState = Any
    ForwardKinematics = InverseKinematics = MoveJP = MoveL = None
    ROS_IMPORT_ERROR = exc


@dataclass
class HoverPlan:
    object_base_m: np.ndarray
    current_ee_m: np.ndarray
    current_tip_m: np.ndarray
    transfer_ee_m: np.ndarray
    hover_ee_m: np.ndarray
    hover_tip_m: np.ndarray
    euler_xyz_rad: tuple[float, float, float]
    pointer_down_tilt_deg: float
    transfer_distance_m: float
    vertical_descent_m: float


class PointerHoverNode(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("pointer_hover_above_nut")
        self.latest_pose: PoseStamped | None = None
        self.latest_joint_state: JointState | None = None
        self.create_subscription(PoseStamped, args.ee_pose_topic, self._on_pose, 10)
        self.create_subscription(JointState, args.joint_state_topic, self._on_joint_state, 10)
        self.move_pose_client = self.create_client(MoveJP, args.move_pose_service)
        self.move_linear_client = self.create_client(MoveL, args.move_linear_service)
        self.ik_client = self.create_client(InverseKinematics, args.ik_service)
        self.fk_client = self.create_client(ForwardKinematics, args.fk_service)

    def _on_pose(self, msg: PoseStamped) -> None:
        self.latest_pose = msg

    def _on_joint_state(self, msg: JointState) -> None:
        self.latest_joint_state = msg

    def wait_for_pose(self, timeout_sec: float) -> PoseStamped:
        deadline = time.monotonic() + timeout_sec
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.latest_pose is not None:
                return self.latest_pose
        raise RuntimeError("Timed out waiting for the current right-arm pose.")

    def wait_for_joint_state(self, timeout_sec: float) -> JointState:
        deadline = time.monotonic() + timeout_sec
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.latest_joint_state is not None:
                return self.latest_joint_state
        raise RuntimeError("Timed out waiting for the current right-arm joint state.")

    def wait_for_services(self, timeout_sec: float) -> None:
        if not self.move_pose_client.wait_for_service(timeout_sec=timeout_sec):
            raise RuntimeError("move_pose service is unavailable")
        if not self.move_linear_client.wait_for_service(timeout_sec=timeout_sec):
            raise RuntimeError("move_linear service is unavailable")

    def wait_for_ik_service(self, timeout_sec: float) -> None:
        if not self.ik_client.wait_for_service(timeout_sec=timeout_sec):
            raise RuntimeError("inverse_kinematics service is unavailable")

    def get_forward_kinematics(
        self, joints: list[float], timeout_sec: float
    ) -> tuple[np.ndarray, tuple[float, float, float]]:
        if not self.fk_client.wait_for_service(timeout_sec=timeout_sec):
            raise RuntimeError("forward_kinematics service is unavailable")
        request = ForwardKinematics.Request()
        request.joints = [float(value) for value in joints]
        future = self.fk_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout_sec)
        if not future.done() or future.result() is None:
            raise RuntimeError("forward_kinematics service timed out")
        response = future.result()
        if not response.success:
            raise RuntimeError("SDK forward kinematics rejected the current joints")
        position = np.array(
            [response.position.x, response.position.y, response.position.z], dtype=np.float64
        )
        euler = (float(response.euler.x), float(response.euler.y), float(response.euler.z))
        return position, euler

    def check_ik(
        self,
        position: np.ndarray,
        euler: tuple[float, float, float],
        seed_joints: list[float],
        timeout_sec: float,
    ) -> tuple[str, list[float]]:
        request = InverseKinematics.Request()
        request.joints = [float(value) for value in seed_joints]
        request.position.x, request.position.y, request.position.z = (float(v) for v in position)
        request.euler.x, request.euler.y, request.euler.z = (float(v) for v in euler)
        future = self.ik_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout_sec)
        if not future.done() or future.result() is None:
            return "timeout", []
        response = future.result()
        return ("success", list(response.joints)) if response.success else ("rejected", [])

    def move_pose(
        self, position: np.ndarray, euler: tuple[float, float, float], speed: float, accel: float,
        timeout_sec: float,
    ) -> str:
        request = MoveJP.Request()
        fill_request(request, position, euler, speed, accel)
        return self._call(self.move_pose_client, request, timeout_sec)

    def move_linear(
        self, position: np.ndarray, euler: tuple[float, float, float], speed: float, accel: float,
        timeout_sec: float,
    ) -> str:
        request = MoveL.Request()
        fill_request(request, position, euler, speed, accel)
        return self._call(self.move_linear_client, request, timeout_sec)

    def _call(self, client, request, timeout_sec: float) -> str:
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout_sec)
        if not future.done() or future.result() is None:
            return "timeout"
        return "success" if future.result().success else "rejected"


def fill_request(request, position, euler, speed, accel) -> None:
    request.position.x, request.position.y, request.position.z = (float(v) for v in position)
    request.euler.x, request.euler.y, request.euler.z = (float(v) for v in euler)
    request.speed = float(speed)
    request.acce = float(accel)
    request.block = True


def parse_vector(text: str) -> np.ndarray:
    try:
        values = np.asarray([float(value.strip()) for value in text.split(",")], dtype=np.float64)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected a comma-separated x,y,z vector.") from exc
    if values.shape != (3,) or not np.all(np.isfinite(values)):
        raise argparse.ArgumentTypeError("Expected exactly three finite values: x,y,z.")
    return values


def read_detection_result(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        result = json.load(file)
    if result.get("status") != "ok":
        raise ValueError(f"{path}: detection status is not ok")
    if "position_base_median_m" not in result.get("aggregate", {}):
        raise ValueError(f"{path}: no base-frame position")
    return result


def latest_result_paths(root: Path, count: int) -> list[Path]:
    candidates = sorted(root.glob("dark_nut_*/result.json"), key=lambda path: path.parent.name)
    usable = []
    for path in candidates:
        try:
            read_detection_result(path)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        usable.append(path)
    if len(usable) < count:
        raise SystemExit(
            f"Found {len(usable)} usable detection result(s) under {root}, need {count}."
        )
    return usable[-count:]


def load_object_positions(paths: list[Path]) -> tuple[np.ndarray, float, float]:
    positions = []
    max_frame_std = 0.0
    for path in paths:
        result = read_detection_result(path)
        aggregate = result.get("aggregate", {})
        positions.append(aggregate["position_base_median_m"])
        std = np.asarray(aggregate.get("position_base_std_m", [math.inf] * 3), dtype=np.float64)
        max_frame_std = max(max_frame_std, float(np.max(std)))

    points = np.asarray(positions, dtype=np.float64)
    max_pairwise = max(
        (float(np.linalg.norm(points[right] - points[left])) for left, right in combinations(range(len(points)), 2)),
        default=0.0,
    )
    return np.mean(points, axis=0), max_pairwise, max_frame_std


def build_manual_pose_report(paths: list[Path]) -> dict:
    entries = []
    for path in paths:
        result = read_detection_result(path)
        aggregate = result["aggregate"]
        representative = result.get("representative_frame", {})
        entries.append(
            {
                "path": path,
                "base": np.asarray(aggregate["position_base_median_m"], dtype=np.float64),
                "base_std": np.asarray(
                    aggregate.get("position_base_std_m", [math.inf] * 3), dtype=np.float64
                ),
                "camera": np.asarray(
                    aggregate.get("position_camera_median_m", [math.nan] * 3), dtype=np.float64
                ),
                "camera_std": np.asarray(
                    aggregate.get("position_camera_std_m", [math.nan] * 3), dtype=np.float64
                ),
                "yaw_base_deg": representative.get("contour_direction_yaw_base_deg"),
                "angle_image_deg": representative.get("angle_image_deg"),
            }
        )

    base_points = np.asarray([entry["base"] for entry in entries], dtype=np.float64)
    camera_points = np.asarray([entry["camera"] for entry in entries], dtype=np.float64)
    center = np.median(base_points, axis=0)
    distances = np.linalg.norm(base_points - center, axis=1)
    max_pairwise = max(
        (float(np.linalg.norm(base_points[right] - base_points[left])) for left, right in combinations(range(len(base_points)), 2)),
        default=0.0,
    )
    yaw_values = [
        float(entry["yaw_base_deg"]) for entry in entries if entry["yaw_base_deg"] is not None
    ]
    return {
        "entries": entries,
        "base_median": center,
        "base_mean": np.mean(base_points, axis=0),
        "base_std": np.std(base_points, axis=0),
        "camera_median": np.nanmedian(camera_points, axis=0),
        "max_pairwise_m": max_pairwise,
        "distance_to_median_m": distances,
        "yaw_base_median_deg": None if not yaw_values else float(np.median(yaw_values)),
    }


def quat_xyzw_to_matrix(quat: np.ndarray) -> np.ndarray:
    quat = quat / np.linalg.norm(quat)
    x, y, z, w = quat
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_to_euler_xyz(quat: np.ndarray) -> tuple[float, float, float]:
    quat = quat / np.linalg.norm(quat)
    x, y, z, w = quat
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    sin_pitch = float(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    pitch = math.asin(sin_pitch)
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def make_hover_plan(
    object_base_m: np.ndarray,
    current_pose: PoseStamped,
    tip_length_m: float,
    tip_axis_ee: np.ndarray,
    hover_m: float,
    sdk_euler_xyz_rad: tuple[float, float, float] | None = None,
) -> HoverPlan:
    position = current_pose.pose.position
    orientation = current_pose.pose.orientation
    current_ee = np.array([position.x, position.y, position.z], dtype=np.float64)
    quat = np.array([orientation.x, orientation.y, orientation.z, orientation.w], dtype=np.float64)
    rotation = quat_xyzw_to_matrix(quat)

    axis = tip_axis_ee / np.linalg.norm(tip_axis_ee)
    pointer_offset_ee = axis * tip_length_m
    pointer_offset_base = rotation @ pointer_offset_ee
    pointer_direction_base = rotation @ axis
    current_tip = current_ee + pointer_offset_base

    down = np.array([0.0, 0.0, -1.0])
    down_alignment = float(np.clip(np.dot(pointer_direction_base, down), -1.0, 1.0))
    tilt_deg = math.degrees(math.acos(down_alignment))

    hover_tip = object_base_m + np.array([0.0, 0.0, hover_m])
    transfer_tip = hover_tip.copy()
    transfer_tip[2] = current_tip[2]
    transfer_ee = transfer_tip - pointer_offset_base
    hover_ee = hover_tip - pointer_offset_base

    return HoverPlan(
        object_base_m=object_base_m,
        current_ee_m=current_ee,
        current_tip_m=current_tip,
        transfer_ee_m=transfer_ee,
        hover_ee_m=hover_ee,
        hover_tip_m=hover_tip,
        euler_xyz_rad=(
            quat_to_euler_xyz(quat) if sdk_euler_xyz_rad is None else sdk_euler_xyz_rad
        ),
        pointer_down_tilt_deg=tilt_deg,
        transfer_distance_m=float(np.linalg.norm(transfer_ee - current_ee)),
        vertical_descent_m=float(transfer_ee[2] - hover_ee[2]),
    )


def validate_plan(plan: HoverPlan, args: argparse.Namespace, max_pairwise: float, max_frame_std: float) -> list[str]:
    problems = []
    single_stage = getattr(args, "single_stage", False)
    if max_pairwise * 1000.0 > args.max_detection_spread_mm:
        problems.append(
            f"detection spread {max_pairwise * 1000.0:.2f} mm exceeds "
            f"{args.max_detection_spread_mm:.2f} mm"
        )
    if max_frame_std * 1000.0 > args.max_frame_std_mm:
        problems.append(
            f"within-run std {max_frame_std * 1000.0:.2f} mm exceeds {args.max_frame_std_mm:.2f} mm"
        )
    if plan.pointer_down_tilt_deg > args.max_tip_tilt_deg:
        if not args.allow_tilted_pointer:
            problems.append(
                f"pointer is tilted {plan.pointer_down_tilt_deg:.1f} deg from base -Z; "
                "use --allow-tilted-pointer only for a rigid pointer whose tip is the lowest point"
            )
        elif plan.pointer_down_tilt_deg > args.max_allowed_tilt_deg:
            problems.append(
                f"pointer tilt {plan.pointer_down_tilt_deg:.1f} deg exceeds tilted-pointer limit "
                f"{args.max_allowed_tilt_deg:.1f} deg"
            )
        elif args.hover < 0.15:
            problems.append("tilted-pointer validation requires --hover of at least 0.15 m")
    planned_distance = (
        float(np.linalg.norm(plan.hover_ee_m - plan.current_ee_m))
        if single_stage
        else plan.transfer_distance_m
    )
    if not single_stage and plan.current_tip_m[2] + 1e-6 < plan.hover_tip_m[2]:
        problems.append("current pointer tip is below the requested hover plane; manually raise it first")
    if planned_distance > args.max_transfer_distance:
        problems.append(
            f"planned distance {planned_distance:.3f} m exceeds {args.max_transfer_distance:.3f} m"
        )
    if not single_stage and plan.vertical_descent_m < -1e-4:
        problems.append("computed linear stage moves upward instead of downward")
    if not single_stage and plan.vertical_descent_m > args.max_vertical_descent:
        problems.append(
            f"vertical descent {plan.vertical_descent_m:.3f} m exceeds {args.max_vertical_descent:.3f} m"
        )
    return problems


def validate_reach_margin(
    plan: HoverPlan,
    joint_state: JointState,
    target_ee_m: np.ndarray | None = None,
) -> tuple[list[str], float, float]:
    elbow_name = "Right_Elbow_Pitch_Joint"
    try:
        elbow_angle = float(joint_state.position[list(joint_state.name).index(elbow_name)])
    except (ValueError, IndexError) as exc:
        raise RuntimeError(f"Joint state does not contain {elbow_name}.") from exc

    target = plan.transfer_ee_m if target_ee_m is None else target_ee_m
    current_radius = float(np.linalg.norm(plan.current_ee_m[:2]))
    target_radius = float(np.linalg.norm(target[:2]))
    outward_extension = target_radius - current_radius
    problems = []
    horizontal_transfer = float(np.linalg.norm(target[:2] - plan.current_ee_m[:2]))
    vertical_transfer = abs(float(target[2] - plan.current_ee_m[2]))
    if (
        abs(elbow_angle) < 0.15
        and horizontal_transfer > 0.01
        and outward_extension > -0.02
        and vertical_transfer < 0.01
    ):
        problems.append(
            f"elbow is nearly straight ({math.degrees(abs(elbow_angle)):.1f} deg) while the target "
            f"requires {horizontal_transfer * 1000.0:.1f} mm of horizontal Cartesian motion without "
            f"retracting the EE radius enough ({outward_extension * 1000.0:+.1f} mm); move the robot "
            "base closer/aligned with the object or bend the elbow, then recapture"
        )
    return problems, elbow_angle, outward_extension


def print_plan(
    plan: HoverPlan,
    max_pairwise: float,
    max_frame_std: float,
    args: argparse.Namespace,
    elbow_angle: float,
    outward_extension: float,
) -> None:
    print("Pointer hover plan (base frame, meters)")
    print("  object xyz:      ", format_vector(plan.object_base_m))
    print("  current ee xyz:  ", format_vector(plan.current_ee_m))
    print("  current tip xyz: ", format_vector(plan.current_tip_m))
    print("  transfer ee xyz: ", format_vector(plan.transfer_ee_m))
    print("  hover ee xyz:    ", format_vector(plan.hover_ee_m))
    print("  hover tip xyz:   ", format_vector(plan.hover_tip_m))
    print("  preserved rpy:   ", format_vector(np.asarray(plan.euler_xyz_rad)))
    print(f"  hover height:     {args.hover * 1000.0:.1f} mm")
    print(f"  pointer down tilt:{plan.pointer_down_tilt_deg:.1f} deg")
    if args.single_stage:
        direct_distance = float(np.linalg.norm(plan.hover_ee_m - plan.current_ee_m))
        tip_vertical_change = float(plan.hover_tip_m[2] - plan.current_tip_m[2])
        print(f"  direct distance:  {direct_distance:.3f} m")
        print(f"  tip vertical move:{tip_vertical_change * 1000.0:+.1f} mm")
        if args.pose_steps > 1:
            print(
                f"  pose steps:       {args.pose_steps} "
                f"(~{direct_distance / args.pose_steps * 1000.0:.1f} mm/step)"
            )
    else:
        print(f"  transfer distance:{plan.transfer_distance_m:.3f} m")
        print(f"  vertical descent: {plan.vertical_descent_m:.3f} m")
    print(f"  elbow pitch:      {math.degrees(elbow_angle):.1f} deg")
    print(f"  outward EE radius:{outward_extension * 1000.0:.1f} mm")
    print(f"  detection spread: {max_pairwise * 1000.0:.2f} mm")
    print(f"  max frame std:    {max_frame_std * 1000.0:.2f} mm")


def print_manual_pose_report(report: dict, args: argparse.Namespace) -> None:
    print("Latest nut pose report (base frame, meters)")
    print("  source files:")
    for entry, distance in zip(report["entries"], report["distance_to_median_m"], strict=True):
        print(
            f"    {entry['path']}  base={format_vector(entry['base'])}  "
            f"dist={distance * 1000.0:.1f} mm"
        )
    print("  object xyz median:", format_vector(report["base_median"]))
    print("  object xyz mean:  ", format_vector(report["base_mean"]))
    print(
        "  base std [mm]:    ",
        format_vector(report["base_std"] * 1000.0),
    )
    print("  camera xyz median:", format_vector(report["camera_median"]))
    if report["yaw_base_median_deg"] is not None:
        print(f"  contour yaw base: {report['yaw_base_median_deg']:.1f} deg")
    print(f"  max spread:       {report['max_pairwise_m'] * 1000.0:.1f} mm")

    hover_tip = report["base_median"] + np.array([0.0, 0.0, args.hover], dtype=np.float64)
    print(f"  manual tip hover: {format_vector(hover_tip)}  ({args.hover * 1000.0:.0f} mm above)")
    print("  manual tip center:", format_vector(report["base_median"]))
    if report["max_pairwise_m"] * 1000.0 > args.max_detection_spread_mm:
        print(
            f"\nWARNING: latest-three spread exceeds {args.max_detection_spread_mm:.1f} mm. "
            "Use this only as a rough manual check, not for automatic motion."
        )
    print("\nREPORT ONLY: no ROS motion service was called and no motion was sent.")


def format_vector(values: np.ndarray) -> str:
    return "[" + ", ".join(f"{value:.6f}" for value in values) + "]"


def interpolated_pose_targets(start: np.ndarray, stop: np.ndarray, steps: int) -> list[np.ndarray]:
    if steps < 1:
        raise ValueError("steps must be at least 1")
    return [start + (stop - start) * (index / steps) for index in range(1, steps + 1)]


def planned_pose_targets(plan: HoverPlan, args: argparse.Namespace) -> list[tuple[str, np.ndarray]]:
    if args.single_stage:
        targets = interpolated_pose_targets(plan.current_ee_m, plan.hover_ee_m, args.pose_steps)
        return [(f"pose {index}/{args.pose_steps}", target) for index, target in enumerate(targets, start=1)]
    return [("transfer", plan.transfer_ee_m), ("hover", plan.hover_ee_m)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results",
        nargs="*",
        type=Path,
        help="Detection result.json files for one fixed nut. Defaults to latest three under detection_data.",
    )
    parser.add_argument("--detection-root", type=Path, default=Path("detection_data"))
    parser.add_argument(
        "--latest",
        type=int,
        default=3,
        help="Number of latest detection results to use when result paths are omitted; default: 3.",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Only print the latest detection pose summary. No ROS motion services are called.",
    )
    parser.add_argument(
        "--tip-length",
        type=float,
        default=None,
        help="Measured distance in meters from right_arm_ee to the fixed pointer tip.",
    )
    parser.add_argument(
        "--tip-axis-ee",
        type=parse_vector,
        default=parse_vector("0,0,-1"),
        help="Pointer direction in right_arm_ee; default 0,0,-1 from supplied right-hand URDF.",
    )
    parser.add_argument("--hover", type=float, default=0.15, help="Tip height above detected nut top, meters.")
    parser.add_argument("--ee-pose-topic", default="/robot1/right_arm/pose_states")
    parser.add_argument("--joint-state-topic", default="/robot1/right_arm/joint_states")
    parser.add_argument("--move-pose-service", default="/robot1/right_arm/move_pose")
    parser.add_argument("--move-linear-service", default="/robot1/right_arm/move_linear")
    parser.add_argument("--ik-service", default="/robot1/right_arm/inverse_kinematics")
    parser.add_argument("--fk-service", default="/robot1/right_arm/forward_kinematics")
    parser.add_argument(
        "--check-ik",
        action="store_true",
        help="Call the controller IK service. Disabled by default because this SDK has crashed on failed IK.",
    )
    parser.add_argument(
        "--probe-ik-path",
        action="store_true",
        help=(
            "Dry-run the planned pose waypoints through the SDK IK service using the current joints as "
            "the first seed. This does not move the robot."
        ),
    )
    parser.add_argument("--speed", type=float, default=0.05)
    parser.add_argument("--accel", type=float, default=0.05)
    parser.add_argument("--pose-timeout", type=float, default=10.0)
    parser.add_argument("--service-timeout", type=float, default=5.0)
    parser.add_argument("--move-timeout", type=float, default=60.0)
    parser.add_argument("--max-tip-tilt-deg", type=float, default=15.0)
    parser.add_argument(
        "--allow-tilted-pointer",
        action="store_true",
        help="Allow a known rigid tilted pointer for high hover validation only.",
    )
    parser.add_argument(
        "--max-allowed-tilt-deg",
        type=float,
        default=45.0,
        help="Hard tilt limit used with --allow-tilted-pointer; default: 45 degrees.",
    )
    parser.add_argument("--max-detection-spread-mm", type=float, default=15.0)
    parser.add_argument("--max-frame-std-mm", type=float, default=3.0)
    parser.add_argument("--max-transfer-distance", type=float, default=0.30)
    parser.add_argument("--max-vertical-descent", type=float, default=0.30)
    parser.add_argument(
        "--single-stage",
        action="store_true",
        help="Move directly to the final hover pose with one SDK move_pose call.",
    )
    parser.add_argument(
        "--pose-steps",
        type=int,
        default=1,
        help=(
            "With --single-stage, split the direct move into N short SDK move_pose waypoints. "
            "This can help the SDK stay on a nearby IK branch; default: 1."
        ),
    )
    parser.add_argument("--execute", action="store_true", help="Actually execute the planned robot motion.")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.latest < 1:
        raise SystemExit("--latest must be at least 1.")
    if args.tip_length is not None and not 0.03 <= args.tip_length <= 0.40:
        raise SystemExit("--tip-length must be in [0.03, 0.40] meters.")
    if not 0.10 <= args.hover <= 0.20:
        raise SystemExit("--hover must be in [0.10, 0.20] meters for this validation step.")
    if args.execute and args.tip_length is None:
        raise SystemExit("--execute requires --tip-length and explicit motion planning.")
    if args.tip_length is None:
        return
    if np.linalg.norm(args.tip_axis_ee) <= 0:
        raise SystemExit("--tip-axis-ee must be nonzero.")
    if args.speed <= 0 or args.accel <= 0:
        raise SystemExit("--speed and --accel must be positive.")
    if not args.max_tip_tilt_deg < args.max_allowed_tilt_deg < 90.0:
        raise SystemExit("Tilt limits must satisfy max-tip-tilt-deg < max-allowed-tilt-deg < 90.")
    if args.single_stage and args.hover < 0.18:
        raise SystemExit("--single-stage requires --hover of at least 0.18 m.")
    if not 1 <= args.pose_steps <= 20:
        raise SystemExit("--pose-steps must be in [1, 20].")
    if args.pose_steps > 1 and not args.single_stage:
        raise SystemExit("--pose-steps is only supported together with --single-stage.")


def main() -> None:
    args = parse_args()
    validate_args(args)
    if not args.results:
        args.results = latest_result_paths(args.detection_root, args.latest)
    if args.report_only or args.tip_length is None:
        report = build_manual_pose_report(args.results)
        print_manual_pose_report(report, args)
        return
    if ROS_IMPORT_ERROR is not None:
        raise SystemExit(
            "Missing ROS/LBot Python interfaces. Source lbot_ws/install/setup.bash before motion planning."
        ) from ROS_IMPORT_ERROR
    object_base, max_pairwise, max_frame_std = load_object_positions(args.results)

    rclpy.init()
    node = PointerHoverNode(args)
    try:
        current_pose = node.wait_for_pose(args.pose_timeout)
        joint_state = node.wait_for_joint_state(args.pose_timeout)
        fk_position, sdk_euler = node.get_forward_kinematics(
            list(joint_state.position), args.service_timeout
        )
        pose_position = np.array(
            [
                current_pose.pose.position.x,
                current_pose.pose.position.y,
                current_pose.pose.position.z,
            ],
            dtype=np.float64,
        )
        fk_position_error = float(np.linalg.norm(fk_position - pose_position))
        if fk_position_error > 0.005:
            raise RuntimeError(
                f"SDK FK and pose_states differ by {fk_position_error * 1000.0:.1f} mm; no motion sent"
            )
        plan = make_hover_plan(
            object_base,
            current_pose,
            args.tip_length,
            args.tip_axis_ee,
            args.hover,
            sdk_euler_xyz_rad=sdk_euler,
        )
        print(f"SDK FK position error: {fk_position_error * 1000.0:.2f} mm")
        reach_target = plan.hover_ee_m if args.single_stage else plan.transfer_ee_m
        reach_problems, elbow_angle, outward_extension = validate_reach_margin(
            plan, joint_state, reach_target
        )
        print_plan(
            plan, max_pairwise, max_frame_std, args, elbow_angle, outward_extension
        )
        problems = validate_plan(plan, args, max_pairwise, max_frame_std)
        problems.extend(reach_problems)
        if problems:
            print("\nSafety checks failed:")
            for problem in problems:
                print(f"  - {problem}")
            raise SystemExit("No motion sent.")

        if args.check_ik or args.probe_ik_path:
            label = "IK path probe" if args.probe_ik_path else "controller IK checking"
            print(f"\nWARNING: {label} is experimental with this SDK build and sends no motion commands.")
            node.wait_for_ik_service(args.service_timeout)
            seed_joints = list(joint_state.position)
            current_status, current_ik_joints = node.check_ik(
                plan.current_ee_m, plan.euler_xyz_rad, seed_joints, args.service_timeout
            )
            print("  current IK:".ljust(22), current_status)
            if current_status == "success":
                print("  current joints:".ljust(22), format_vector(np.asarray(current_ik_joints)))
            else:
                raise SystemExit(
                    "Current-pose IK failed; no motion sent. The SDK IK cannot reproduce the current "
                    "FK pose with the reported Euler angles, so inspect Euler/tool-frame conventions "
                    "before using pose targets."
                )
            ik_failed = False
            targets = planned_pose_targets(plan, args) if args.probe_ik_path else [
                ("transfer", plan.transfer_ee_m),
                ("hover", plan.hover_ee_m),
            ]
            for label, target in targets:
                status, joints = node.check_ik(
                    target, plan.euler_xyz_rad, seed_joints, args.service_timeout
                )
                print(f"  {label} IK:".ljust(22), status)
                if status != "success":
                    ik_failed = True
                    break
                print(f"  {label} joints:".ljust(22), format_vector(np.asarray(joints)))
                seed_joints = joints
            if ik_failed:
                raise SystemExit(
                    "IK preflight failed; no motion sent. Inspect the lbot driver terminal for its last-error text."
                )

        if not args.execute:
            if args.allow_tilted_pointer and plan.pointer_down_tilt_deg > args.max_tip_tilt_deg:
                print(
                    "\nTILTED POINTER MODE: verify the pointer is rigid, its measured axis/length is correct, "
                    "and no finger or hand part extends below its tip."
                )
            print("\nDRY RUN: no motion sent. Inspect the plan, clear the workspace, and keep emergency stop ready.")
            print("Re-run with --execute only after verifying the physical pointer length, axis, and current orientation.")
            return

        if args.single_stage:
            stage_description = (
                "one joint-interpolated stage"
                if args.pose_steps == 1
                else f"{args.pose_steps} short joint-interpolated pose stages"
            )
        else:
            stage_description = "two stages"
        print(f"\nThis will move the right arm in {stage_description} and will not move the fingers.")
        print("Type MOVE to continue: ", end="", flush=True)
        if input().strip() != "MOVE":
            raise SystemExit("Confirmation declined; no motion sent.")

        node.wait_for_services(args.service_timeout)
        if args.single_stage:
            targets = interpolated_pose_targets(
                plan.current_ee_m, plan.hover_ee_m, args.pose_steps
            )
            for index, target in enumerate(targets, start=1):
                if args.pose_steps == 1:
                    print("Stage 1/1: joint-interpolated move directly to the final hover pose")
                else:
                    print(
                        f"Stage {index}/{args.pose_steps}: short joint-interpolated pose move to "
                        f"{format_vector(target)}"
                    )
                result = node.move_pose(
                    target, plan.euler_xyz_rad, args.speed, args.accel, args.move_timeout
                )
                if result == "timeout":
                    raise SystemExit(
                        f"Stage {index}/{args.pose_steps} timed out: the robot may still be moving. "
                        "Do not send another command; stop and inspect the robot."
                    )
                if result != "success":
                    raise SystemExit(
                        f"Stage {index}/{args.pose_steps} was rejected by the controller at "
                        f"{format_vector(target)}. Stop and inspect the robot; no further waypoint "
                        "was sent."
                    )
            print("Hover move completed. Do not descend further; visually measure pointer-to-nut alignment.")
            return

        print("Stage 1/2: joint move to horizontal alignment at current safe tip height")
        stage1 = node.move_pose(
            plan.transfer_ee_m, plan.euler_xyz_rad, args.speed, args.accel, args.move_timeout
        )
        if stage1 != "success":
            if stage1 == "timeout":
                raise SystemExit(
                    "Stage 1 timed out: the robot may still be moving. Do not send another command; "
                    "stop and inspect the robot. Stage 2 was not sent."
                )
            raise SystemExit(
                "Stage 1 was rejected by the controller. Inspect the lbot driver terminal for the "
                "'Right arm move_pose failed' last-error text. Stage 2 was not sent."
            )
        print("Stage 2/2: low-speed linear move to requested hover height")
        stage2 = node.move_linear(
            plan.hover_ee_m, plan.euler_xyz_rad, args.speed, args.accel, args.move_timeout
        )
        if stage2 != "success":
            if stage2 == "timeout":
                raise SystemExit(
                    "Stage 2 timed out: the robot may still be moving. Stop and inspect the robot."
                )
            raise SystemExit(
                "Stage 2 was rejected by the controller. Inspect the lbot driver terminal for its last-error text."
            )
        print("Hover move completed. Do not descend further; visually measure pointer-to-nut alignment.")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
