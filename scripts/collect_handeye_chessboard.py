#!/usr/bin/env python3
"""Collect eye-in-hand calibration samples with a chessboard target."""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

try:
    import cv2
except Exception as exc:  # pragma: no cover
    raise SystemExit(
        "Missing cv2. Install OpenCV for the system ROS Python:\n"
        "  sudo apt install python3-opencv"
    ) from exc


@dataclass
class BoardPose:
    rvec: np.ndarray
    tvec: np.ndarray
    reprojection_error_px: float
    stamp_sec: int
    stamp_nanosec: int
    corners_found: int


class HandEyeChessboardCollector(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("handeye_chessboard_collector")
        self.args = args
        self.lock = threading.Lock()
        self.camera_matrix: np.ndarray | None = None
        self.dist_coeffs: np.ndarray | None = None
        self.latest_board: BoardPose | None = None
        self.latest_ee_pose: PoseStamped | None = None
        self.sample_count = self.count_existing_samples(args.output)
        self.pattern_size = (args.pattern_cols, args.pattern_rows)
        self.object_points = self.make_object_points(
            args.pattern_cols, args.pattern_rows, args.square_size
        )

        self.create_subscription(CameraInfo, args.camera_info_topic, self.on_camera_info, 10)
        self.create_subscription(Image, args.image_topic, self.on_image, 10)
        self.create_subscription(PoseStamped, args.ee_pose_topic, self.on_ee_pose, 10)
        self.create_timer(1.0, self.print_status)

        self.get_logger().info("Hand-eye chessboard collector started.")
        self.get_logger().info(
            f"inner corners: {args.pattern_cols} x {args.pattern_rows}, "
            f"square={args.square_size:.4f} m"
        )
        self.get_logger().info(f"image:       {args.image_topic}")
        self.get_logger().info(f"camera_info: {args.camera_info_topic}")
        self.get_logger().info(f"ee_pose:     {args.ee_pose_topic}")
        self.get_logger().info(f"output:      {args.output}")
        self.get_logger().info("Press Enter to record a sample, type q then Enter to quit.")

    @staticmethod
    def count_existing_samples(path: str) -> int:
        p = Path(path)
        if not p.exists():
            return 0
        with p.open("r", encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())

    @staticmethod
    def make_object_points(cols: int, rows: int, square_size: float) -> np.ndarray:
        points = np.zeros((rows * cols, 3), dtype=np.float64)
        grid_x, grid_y = np.meshgrid(np.arange(cols), np.arange(rows))
        points[:, 0] = grid_x.reshape(-1) * square_size
        points[:, 1] = grid_y.reshape(-1) * square_size
        return points

    def on_camera_info(self, msg: CameraInfo) -> None:
        with self.lock:
            self.camera_matrix = np.array(msg.k, dtype=np.float64).reshape(3, 3)
            self.dist_coeffs = np.array(msg.d, dtype=np.float64).reshape(-1, 1)

    def on_ee_pose(self, msg: PoseStamped) -> None:
        with self.lock:
            self.latest_ee_pose = msg

    def on_image(self, msg: Image) -> None:
        with self.lock:
            if self.camera_matrix is None or self.dist_coeffs is None:
                return
            camera_matrix = self.camera_matrix.copy()
            dist_coeffs = self.dist_coeffs.copy()

        try:
            gray = image_msg_to_gray(msg)
        except ValueError as exc:
            self.get_logger().warn(str(exc), throttle_duration_sec=5.0)
            return

        found, corners = self.find_corners(gray)
        if not found:
            with self.lock:
                self.latest_board = None
            return

        ok, rvec, tvec = cv2.solvePnP(
            self.object_points,
            corners.reshape(-1, 2),
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            return

        error = reprojection_error(
            self.object_points, corners.reshape(-1, 2), rvec, tvec, camera_matrix, dist_coeffs
        )
        board = BoardPose(
            rvec=rvec.reshape(3),
            tvec=tvec.reshape(3),
            reprojection_error_px=error,
            stamp_sec=msg.header.stamp.sec,
            stamp_nanosec=msg.header.stamp.nanosec,
            corners_found=len(corners),
        )
        with self.lock:
            self.latest_board = board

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

    def print_status(self) -> None:
        with self.lock:
            board = self.latest_board
            ee_pose = self.latest_ee_pose
            has_camera_info = self.camera_matrix is not None

        board_text = "no chessboard"
        if board is not None:
            board_text = (
                f"corners={board.corners_found}, "
                f"t_camera_board=[{board.tvec[0]:.3f}, {board.tvec[1]:.3f}, {board.tvec[2]:.3f}] m, "
                f"err={board.reprojection_error_px:.2f}px"
            )
        self.get_logger().info(
            f"samples={self.sample_count}, camera_info={'yes' if has_camera_info else 'no'}, "
            f"ee={'yes' if ee_pose is not None else 'no'}, {board_text}"
        )

    def record_sample(self) -> bool:
        with self.lock:
            board = self.latest_board
            ee_pose = self.latest_ee_pose
            camera_matrix = None if self.camera_matrix is None else self.camera_matrix.copy()
            dist_coeffs = None if self.dist_coeffs is None else self.dist_coeffs.copy()

        if board is None:
            print("Cannot record: no chessboard detected.")
            return False
        if ee_pose is None:
            print("Cannot record: no right arm ee pose received.")
            return False
        if camera_matrix is None or dist_coeffs is None:
            print("Cannot record: no CameraInfo received.")
            return False

        sample = {
            "sample_index": self.sample_count + 1,
            "created_time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "frames": {
                "base_frame": ee_pose.header.frame_id,
                "ee_frame": self.args.ee_frame,
                "camera_frame": self.args.camera_frame,
                "board_frame": self.args.board_frame,
            },
            "T_base_ee": pose_msg_to_transform(ee_pose),
            "T_camera_board": rvec_tvec_to_transform(board.rvec, board.tvec),
            "raw": {
                "target_type": "chessboard",
                "pattern_cols_inner_corners": self.args.pattern_cols,
                "pattern_rows_inner_corners": self.args.pattern_rows,
                "square_size_m": self.args.square_size,
                "corners_found": board.corners_found,
                "reprojection_error_px": board.reprojection_error_px,
                "camera_image_stamp": {
                    "sec": board.stamp_sec,
                    "nanosec": board.stamp_nanosec,
                },
                "ee_pose_stamp": {
                    "sec": ee_pose.header.stamp.sec,
                    "nanosec": ee_pose.header.stamp.nanosec,
                },
                "camera_matrix": camera_matrix.reshape(-1).tolist(),
                "dist_coeffs": dist_coeffs.reshape(-1).tolist(),
            },
        }

        output_path = Path(self.args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

        self.sample_count += 1
        print(
            f"Recorded sample {self.sample_count}: "
            f"T_camera_board translation={sample['T_camera_board']['translation_m']}, "
            f"T_base_ee translation={sample['T_base_ee']['translation_m']}"
        )
        return True


def image_msg_to_gray(msg: Image) -> np.ndarray:
    h, w = msg.height, msg.width
    enc = msg.encoding.lower()
    if enc in ("mono8", "8uc1"):
        return np.frombuffer(msg.data, dtype=np.uint8).reshape(h, w)
    if enc in ("bgr8", "rgb8"):
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, w, 3)
        code = cv2.COLOR_BGR2GRAY if enc == "bgr8" else cv2.COLOR_RGB2GRAY
        return cv2.cvtColor(arr, code)
    if enc in ("bgra8", "rgba8"):
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, w, 4)
        code = cv2.COLOR_BGRA2GRAY if enc == "bgra8" else cv2.COLOR_RGBA2GRAY
        return cv2.cvtColor(arr, code)
    if enc in ("yuyv", "yuyv422"):
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, w, 2)
        return cv2.cvtColor(arr, cv2.COLOR_YUV2GRAY_YUY2)
    raise ValueError(f"Unsupported image encoding: {msg.encoding}")


def pose_msg_to_transform(msg: PoseStamped) -> dict[str, Any]:
    p = msg.pose.position
    q = msg.pose.orientation
    return {
        "translation_m": [float(p.x), float(p.y), float(p.z)],
        "rotation_quat_xyzw": normalize_quat([q.x, q.y, q.z, q.w]),
    }


def rvec_tvec_to_transform(rvec: np.ndarray, tvec: np.ndarray) -> dict[str, Any]:
    rotation_matrix, _ = cv2.Rodrigues(rvec.reshape(3, 1))
    quat = rotation_matrix_to_quat_xyzw(rotation_matrix)
    return {
        "translation_m": [float(v) for v in tvec.reshape(3)],
        "rotation_quat_xyzw": quat,
        "rotation_matrix_row_major": rotation_matrix.reshape(-1).astype(float).tolist(),
        "rvec_rodrigues": rvec.reshape(3).astype(float).tolist(),
    }


def reprojection_error(
    object_points: np.ndarray,
    image_points: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> float:
    projected, _ = cv2.projectPoints(object_points, rvec, tvec, camera_matrix, dist_coeffs)
    projected = projected.reshape(-1, 2)
    return float(np.mean(np.linalg.norm(projected - image_points, axis=1)))


def rotation_matrix_to_quat_xyzw(r: np.ndarray) -> list[float]:
    trace = float(np.trace(r))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (r[2, 1] - r[1, 2]) / s
        qy = (r[0, 2] - r[2, 0]) / s
        qz = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        qw = (r[2, 1] - r[1, 2]) / s
        qx = 0.25 * s
        qy = (r[0, 1] + r[1, 0]) / s
        qz = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        qw = (r[0, 2] - r[2, 0]) / s
        qx = (r[0, 1] + r[1, 0]) / s
        qy = 0.25 * s
        qz = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        qw = (r[1, 0] - r[0, 1]) / s
        qx = (r[0, 2] + r[2, 0]) / s
        qy = (r[1, 2] + r[2, 1]) / s
        qz = 0.25 * s
    return normalize_quat([qx, qy, qz, qw])


def normalize_quat(quat: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in quat))
    if norm <= 0.0:
        return [0.0, 0.0, 0.0, 1.0]
    return [float(v / norm) for v in quat]


def input_thread(node: HandEyeChessboardCollector) -> None:
    while rclpy.ok():
        try:
            text = input()
        except EOFError:
            rclpy.shutdown()
            return
        if text.strip().lower() in {"q", "quit", "exit"}:
            rclpy.shutdown()
            return
        node.record_sample()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-topic", default="/camera/color/image_raw")
    parser.add_argument("--camera-info-topic", default="/camera/color/camera_info")
    parser.add_argument("--ee-pose-topic", default="/robot1/right_arm/pose_states")
    parser.add_argument("--output", default="calibration_data/handeye_chessboard_samples.jsonl")
    parser.add_argument("--pattern-cols", type=int, default=8, help="Number of inner corners per row.")
    parser.add_argument("--pattern-rows", type=int, default=11, help="Number of inner corners per column.")
    parser.add_argument("--square-size", type=float, default=0.015, help="Chessboard square size in meters.")
    parser.add_argument("--ee-frame", default="right_arm_ee")
    parser.add_argument("--camera-frame", default="camera_color_optical_frame")
    parser.add_argument("--board-frame", default="chessboard")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.pattern_cols <= 1 or args.pattern_rows <= 1:
        raise SystemExit("Pattern size must be inner corner counts, both greater than 1.")
    if args.square_size <= 0.0:
        raise SystemExit("--square-size must be positive, in meters.")

    rclpy.init()
    node = HandEyeChessboardCollector(args)
    thread = threading.Thread(target=input_thread, args=(node,), daemon=True)
    thread.start()

    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
