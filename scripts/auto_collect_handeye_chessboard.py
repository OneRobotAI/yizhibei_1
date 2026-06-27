#!/usr/bin/env python3
"""Automatically move the right arm and collect eye-in-hand chessboard samples.

Default mode is dry-run. Add --execute to move the robot.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Vector3
from lbot_arm_interfaces.srv import MoveJP
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

from collect_handeye_chessboard import (
    image_msg_to_gray,
    pose_msg_to_transform,
    reprojection_error,
    rvec_tvec_to_transform,
)

try:
    import cv2
except Exception as exc:  # pragma: no cover
    raise SystemExit(
        "Missing cv2. Install OpenCV for the system ROS Python:\n"
        "  sudo apt install python3-opencv"
    ) from exc


class AutoHandEyeCollector(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("auto_handeye_chessboard_collector")
        self.args = args
        self.camera_matrix: np.ndarray | None = None
        self.dist_coeffs: np.ndarray | None = None
        self.latest_image: Image | None = None
        self.latest_ee_pose: PoseStamped | None = None
        self.pattern_size = (args.pattern_cols, args.pattern_rows)
        self.object_points = self.make_object_points(
            args.pattern_cols, args.pattern_rows, args.square_size
        )

        self.create_subscription(CameraInfo, args.camera_info_topic, self.on_camera_info, 10)
        self.create_subscription(Image, args.image_topic, self.on_image, 10)
        self.create_subscription(PoseStamped, args.ee_pose_topic, self.on_ee_pose, 10)
        self.move_client = self.create_client(MoveJP, args.move_pose_service)

    @staticmethod
    def make_object_points(cols: int, rows: int, square_size: float) -> np.ndarray:
        points = np.zeros((rows * cols, 3), dtype=np.float64)
        grid_x, grid_y = np.meshgrid(np.arange(cols), np.arange(rows))
        points[:, 0] = grid_x.reshape(-1) * square_size
        points[:, 1] = grid_y.reshape(-1) * square_size
        return points

    def on_camera_info(self, msg: CameraInfo) -> None:
        self.camera_matrix = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        self.dist_coeffs = np.array(msg.d, dtype=np.float64).reshape(-1, 1)

    def on_image(self, msg: Image) -> None:
        self.latest_image = msg

    def on_ee_pose(self, msg: PoseStamped) -> None:
        self.latest_ee_pose = msg

    def wait_for_inputs(self) -> None:
        deadline = time.monotonic() + self.args.start_timeout
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
            if (
                self.camera_matrix is not None
                and self.dist_coeffs is not None
                and self.latest_image is not None
                and self.latest_ee_pose is not None
            ):
                return
        raise SystemExit("Timed out waiting for image, camera_info, or right arm pose.")

    def detect_board(self) -> dict[str, Any] | None:
        if self.latest_image is None or self.camera_matrix is None or self.dist_coeffs is None:
            return None

        msg = self.latest_image
        gray = image_msg_to_gray(msg)
        found, corners = self.find_corners(gray)
        if not found:
            return None

        ok, rvec, tvec = cv2.solvePnP(
            self.object_points,
            corners.reshape(-1, 2),
            self.camera_matrix,
            self.dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            return None

        error = reprojection_error(
            self.object_points,
            corners.reshape(-1, 2),
            rvec,
            tvec,
            self.camera_matrix,
            self.dist_coeffs,
        )
        return {
            "T_camera_board": rvec_tvec_to_transform(rvec.reshape(3), tvec.reshape(3)),
            "corners_found": int(len(corners)),
            "reprojection_error_px": float(error),
            "camera_image_stamp": {
                "sec": int(msg.header.stamp.sec),
                "nanosec": int(msg.header.stamp.nanosec),
            },
            "camera_matrix": self.camera_matrix.reshape(-1).astype(float).tolist(),
            "dist_coeffs": self.dist_coeffs.reshape(-1).astype(float).tolist(),
        }

    def find_corners(self, gray: np.ndarray) -> tuple[bool, np.ndarray]:
        if hasattr(cv2, "findChessboardCornersSB"):
            flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE
            found, corners = cv2.findChessboardCornersSB(gray, self.pattern_size, flags)
            if found:
                return True, corners.astype(np.float64)

        flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
        found, corners = cv2.findChessboardCorners(gray, self.pattern_size, flags)
        if not found:
            return False, np.empty((0, 1, 2), dtype=np.float64)
        criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.001,
        )
        refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        return True, refined.astype(np.float64)

    def wait_for_board(self) -> dict[str, Any] | None:
        deadline = time.monotonic() + self.args.detect_timeout
        best: dict[str, Any] | None = None
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
            detected = self.detect_board()
            if detected is not None:
                best = detected
                if detected["reprojection_error_px"] <= self.args.max_reprojection_error:
                    return detected
        return best

    def move_pose(self, target: dict[str, Any]) -> bool:
        if not self.move_client.wait_for_service(timeout_sec=self.args.service_timeout):
            raise SystemExit(f"Service not available: {self.args.move_pose_service}")

        request = MoveJP.Request()
        request.position = Vector3(x=target["x"], y=target["y"], z=target["z"])
        request.euler = Vector3(x=target["roll"], y=target["pitch"], z=target["yaw"])
        request.speed = float(self.args.speed)
        request.acce = float(self.args.accel)
        request.block = True

        future = self.move_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=self.args.move_timeout)
        if not future.done():
            self.get_logger().error("move_pose timed out")
            return False
        response = future.result()
        if response is None or not response.success:
            self.get_logger().error("move_pose failed")
            return False
        return True

    def record_sample(
        self,
        output_file: Path,
        index: int,
        target: dict[str, Any],
        board: dict[str, Any],
    ) -> None:
        if self.latest_ee_pose is None:
            raise RuntimeError("No ee pose available.")

        sample = {
            "sample_index": index,
            "created_time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "frames": {
                "base_frame": self.latest_ee_pose.header.frame_id,
                "ee_frame": self.args.ee_frame,
                "camera_frame": self.args.camera_frame,
                "board_frame": self.args.board_frame,
            },
            "target_pose_command": target,
            "T_base_ee": pose_msg_to_transform(self.latest_ee_pose),
            "T_camera_board": board["T_camera_board"],
            "raw": {
                "target_type": "chessboard",
                "pattern_cols_inner_corners": self.args.pattern_cols,
                "pattern_rows_inner_corners": self.args.pattern_rows,
                "square_size_m": self.args.square_size,
                "corners_found": board["corners_found"],
                "reprojection_error_px": board["reprojection_error_px"],
                "camera_image_stamp": board["camera_image_stamp"],
                "ee_pose_stamp": {
                    "sec": int(self.latest_ee_pose.header.stamp.sec),
                    "nanosec": int(self.latest_ee_pose.header.stamp.nanosec),
                },
                "camera_matrix": board["camera_matrix"],
                "dist_coeffs": board["dist_coeffs"],
            },
        }
        with output_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")


def quat_to_euler_xyz(q: list[float]) -> tuple[float, float, float]:
    x, y, z, w = q
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm

    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def current_pose_as_xyz_rpy(msg: PoseStamped) -> dict[str, float]:
    p = msg.pose.position
    q = msg.pose.orientation
    roll, pitch, yaw = quat_to_euler_xyz([q.x, q.y, q.z, q.w])
    return {
        "x": float(p.x),
        "y": float(p.y),
        "z": float(p.z),
        "roll": float(roll),
        "pitch": float(pitch),
        "yaw": float(yaw),
    }


def generate_offsets(trans_step: float, z_step: float, angle_rad: float) -> list[tuple[float, ...]]:
    t = trans_step
    z = z_step
    a = angle_rad
    return [
        (0, 0, 0, 0, 0, 0),
        (-t, 0, 0, 0, a, 0),
        (t, 0, 0, 0, -a, 0),
        (0, -t, 0, -a, 0, 0),
        (0, t, 0, a, 0, 0),
        (-t, -t, 0, -a, a, 0),
        (-t, t, 0, a, a, 0),
        (t, -t, 0, -a, -a, 0),
        (t, t, 0, a, -a, 0),
        (0, 0, z, a, 0, 0),
        (0, 0, -z, -a, 0, 0),
        (-t, 0, z, 0, a, a),
        (t, 0, z, 0, -a, -a),
        (0, -t, z, -a, 0, a),
        (0, t, z, a, 0, -a),
        (-t, 0, -z, 0, -a, a),
        (t, 0, -z, 0, a, -a),
        (0, -t, -z, a, 0, a),
        (0, t, -z, -a, 0, -a),
        (-0.5 * t, -0.5 * t, 0, 0, 0, a),
        (-0.5 * t, 0.5 * t, 0, 0, 0, -a),
        (0.5 * t, -0.5 * t, 0, a, -a, a),
        (0.5 * t, 0.5 * t, 0, -a, a, -a),
        (0, 0, 0.5 * z, a, a, 0),
        (0, 0, -0.5 * z, -a, -a, 0),
    ]


def make_targets(start: dict[str, float], args: argparse.Namespace) -> list[dict[str, float]]:
    offsets = generate_offsets(
        args.translation_step,
        args.z_step,
        math.radians(args.angle_step_deg),
    )
    targets = []
    for dx, dy, dz, dr, dp, dyaw in offsets[: args.samples]:
        targets.append(
            {
                "x": start["x"] + dx,
                "y": start["y"] + dy,
                "z": start["z"] + dz,
                "roll": start["roll"] + dr,
                "pitch": start["pitch"] + dp,
                "yaw": start["yaw"] + dyaw,
            }
        )
    return targets


def write_plan(path: Path, args: argparse.Namespace, start: dict[str, float], targets: list[dict[str, float]]) -> None:
    plan = {
        "created_time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "execute": args.execute,
        "start_pose_xyz_rpy": start,
        "targets": targets,
        "args": vars(args),
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=2)
        f.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-topic", default="/camera/color/image_raw")
    parser.add_argument("--camera-info-topic", default="/camera/color/camera_info")
    parser.add_argument("--ee-pose-topic", default="/robot1/right_arm/pose_states")
    parser.add_argument("--move-pose-service", default="/robot1/right_arm/move_pose")
    parser.add_argument("--output-root", default="calibration_data")
    parser.add_argument("--samples", type=int, default=25)
    parser.add_argument("--pattern-cols", type=int, default=7)
    parser.add_argument("--pattern-rows", type=int, default=10)
    parser.add_argument("--square-size", type=float, default=0.015)
    parser.add_argument("--translation-step", type=float, default=0.03)
    parser.add_argument("--z-step", type=float, default=0.02)
    parser.add_argument("--angle-step-deg", type=float, default=8.0)
    parser.add_argument("--speed", type=float, default=0.15)
    parser.add_argument("--accel", type=float, default=0.15)
    parser.add_argument("--settle-sec", type=float, default=1.0)
    parser.add_argument("--start-timeout", type=float, default=10.0)
    parser.add_argument("--detect-timeout", type=float, default=4.0)
    parser.add_argument("--service-timeout", type=float, default=5.0)
    parser.add_argument("--move-timeout", type=float, default=20.0)
    parser.add_argument("--max-reprojection-error", type=float, default=1.0)
    parser.add_argument("--ee-frame", default="right_arm_ee")
    parser.add_argument("--camera-frame", default="camera_color_optical_frame")
    parser.add_argument("--board-frame", default="chessboard")
    parser.add_argument("--execute", action="store_true", help="Actually move the robot.")
    parser.add_argument("--stop-on-move-fail", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.samples < 1 or args.samples > 25:
        raise SystemExit("--samples must be between 1 and 25.")
    if args.speed <= 0 or args.accel <= 0:
        raise SystemExit("--speed and --accel must be positive.")

    rclpy.init()
    node = AutoHandEyeCollector(args)
    try:
        node.wait_for_inputs()
        assert node.latest_ee_pose is not None
        start = current_pose_as_xyz_rpy(node.latest_ee_pose)
        targets = make_targets(start, args)

        stamp = time.strftime("%Y%m%d_%H%M%S")
        output_dir = Path(args.output_root) / f"auto_handeye_{stamp}"
        output_dir.mkdir(parents=True, exist_ok=False)
        sample_file = output_dir / "handeye_chessboard_samples.jsonl"
        plan_file = output_dir / "motion_plan.json"
        write_plan(plan_file, args, start, targets)

        print(f"Output directory: {output_dir}")
        print(f"Motion plan: {plan_file}")
        print("Start pose xyz/rpy:", start)
        print(f"Generated {len(targets)} target poses.")

        if not args.execute:
            print("Dry-run only. Re-run with --execute to move and collect.")
            return

        initial_board = node.wait_for_board()
        if initial_board is None:
            raise SystemExit("No chessboard detected at the start pose. Adjust view before executing.")
        print(
            "Initial chessboard detected, reprojection error:",
            initial_board["reprojection_error_px"],
        )

        recorded = 0
        for i, target in enumerate(targets, 1):
            print(f"\n[{i}/{len(targets)}] Moving to target:", target)
            ok = node.move_pose(target)
            if not ok:
                if args.stop_on_move_fail:
                    print("Move failed; stopping because --stop-on-move-fail is set.")
                    break
                print("Move failed; skipping this target and continuing.")
                continue
            time.sleep(args.settle_sec)
            for _ in range(5):
                rclpy.spin_once(node, timeout_sec=0.1)

            board = node.wait_for_board()
            if board is None:
                print("No chessboard detected; skipping this pose.")
                continue
            if board["reprojection_error_px"] > args.max_reprojection_error:
                print(
                    "Chessboard detected but reprojection error is high; skipping:",
                    board["reprojection_error_px"],
                )
                continue
            recorded += 1
            node.record_sample(sample_file, recorded, target, board)
            print(
                f"Recorded sample {recorded}, err={board['reprojection_error_px']:.3f}px"
            )

        print(f"\nDone. Recorded {recorded} samples in {sample_file}")
        if recorded >= 10:
            print("Solve with:")
            print(
                f"  python3 scripts/solve_handeye_from_samples.py "
                f"--samples {sample_file} --output {output_dir / 'T_ee_camera.json'}"
            )
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
