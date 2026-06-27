#!/usr/bin/env python3
"""Solve eye-in-hand calibration from collected JSONL samples."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    import cv2
except Exception as exc:  # pragma: no cover
    raise SystemExit(
        "Missing cv2. Install OpenCV for the system ROS Python:\n"
        "  sudo apt install python3-opencv"
    ) from exc


METHODS = {
    "tsai": cv2.CALIB_HAND_EYE_TSAI,
    "park": cv2.CALIB_HAND_EYE_PARK,
    "horaud": cv2.CALIB_HAND_EYE_HORAUD,
    "andreff": cv2.CALIB_HAND_EYE_ANDREFF,
    "daniilidis": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


def quat_xyzw_to_matrix(q: list[float]) -> np.ndarray:
    x, y, z, w = normalize_quat(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def matrix_to_quat_xyzw(r: np.ndarray) -> list[float]:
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


def normalize_quat(q: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in q))
    if norm <= 0.0:
        return [0.0, 0.0, 0.0, 1.0]
    return [float(v / norm) for v in q]


def transform_to_rt(transform: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    r = quat_xyzw_to_matrix(transform["rotation_quat_xyzw"])
    t = np.array(transform["translation_m"], dtype=np.float64).reshape(3, 1)
    return r, t


def rt_to_matrix(r: np.ndarray, t: np.ndarray) -> np.ndarray:
    h = np.eye(4, dtype=np.float64)
    h[:3, :3] = r
    h[:3, 3] = t.reshape(3)
    return h


def matrix_to_transform(h: np.ndarray) -> dict[str, Any]:
    r = h[:3, :3]
    t = h[:3, 3]
    return {
        "translation_m": [float(v) for v in t],
        "rotation_quat_xyzw": matrix_to_quat_xyzw(r),
        "rotation_matrix_row_major": r.reshape(-1).astype(float).tolist(),
        "homogeneous_matrix_row_major": h.reshape(-1).astype(float).tolist(),
    }


def load_samples(path: Path) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                sample = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if "T_base_ee" not in sample or "T_camera_board" not in sample:
                raise SystemExit(f"Missing transform fields at {path}:{line_no}")
            samples.append(sample)
    return samples


def solve(samples: list[dict[str, Any]], method: str) -> tuple[np.ndarray, np.ndarray]:
    r_gripper2base = []
    t_gripper2base = []
    r_target2cam = []
    t_target2cam = []

    for sample in samples:
        r_be, t_be = transform_to_rt(sample["T_base_ee"])
        r_cb, t_cb = transform_to_rt(sample["T_camera_board"])
        r_gripper2base.append(r_be)
        t_gripper2base.append(t_be)
        r_target2cam.append(r_cb)
        t_target2cam.append(t_cb)

    return cv2.calibrateHandEye(
        r_gripper2base,
        t_gripper2base,
        r_target2cam,
        t_target2cam,
        method=METHODS[method],
    )


def board_consistency_errors(samples: list[dict[str, Any]], h_ee_camera: np.ndarray) -> dict[str, float]:
    translations = []
    rotations = []
    for sample in samples:
        r_be, t_be = transform_to_rt(sample["T_base_ee"])
        r_cb, t_cb = transform_to_rt(sample["T_camera_board"])
        h_base_ee = rt_to_matrix(r_be, t_be)
        h_camera_board = rt_to_matrix(r_cb, t_cb)
        h_base_board = h_base_ee @ h_ee_camera @ h_camera_board
        translations.append(h_base_board[:3, 3])
        rotations.append(h_base_board[:3, :3])

    trans = np.vstack(translations)
    center = np.mean(trans, axis=0)
    trans_errors = np.linalg.norm(trans - center, axis=1)

    r_ref = rotations[0]
    rot_errors = []
    for r in rotations:
        delta = r_ref.T @ r
        cos_angle = (np.trace(delta) - 1.0) / 2.0
        cos_angle = float(np.clip(cos_angle, -1.0, 1.0))
        rot_errors.append(abs(math.degrees(math.acos(cos_angle))))

    return {
        "base_board_translation_mean_m": center.astype(float).tolist(),
        "translation_error_mean_m": float(np.mean(trans_errors)),
        "translation_error_max_m": float(np.max(trans_errors)),
        "rotation_error_mean_deg": float(np.mean(rot_errors)),
        "rotation_error_max_deg": float(np.max(rot_errors)),
    }


def write_result(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", default="calibration_data/handeye_chessboard_samples.jsonl")
    parser.add_argument("--output", default="calibration_data/T_ee_camera.json")
    parser.add_argument("--method", choices=sorted(METHODS), default="tsai")
    parser.add_argument("--min-samples", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples = load_samples(Path(args.samples))
    if len(samples) < args.min_samples:
        raise SystemExit(f"Need at least {args.min_samples} samples, got {len(samples)}.")

    r, t = solve(samples, args.method)
    h_ee_camera = rt_to_matrix(r, t)
    h_camera_ee = np.linalg.inv(h_ee_camera)
    first_frames = samples[0].get("frames", {})

    result = {
        "created_time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "method": f"opencv_calibrateHandEye_{args.method}",
        "sample_file": args.samples,
        "sample_count": len(samples),
        "frame_convention": {
            "base_frame": first_frames.get("base_frame", "base_link"),
            "ee_frame": first_frames.get("ee_frame", "right_arm_ee"),
            "camera_frame": first_frames.get("camera_frame", "camera_color_optical_frame"),
            "board_frame": first_frames.get("board_frame", "chessboard"),
            "transform_direction": "T_ee_camera",
        },
        "T_ee_camera": matrix_to_transform(h_ee_camera),
        "T_camera_ee": matrix_to_transform(h_camera_ee),
        "consistency_check": board_consistency_errors(samples, h_ee_camera),
    }

    write_result(Path(args.output), result)
    print(f"Wrote {args.output}")
    print("T_ee_camera translation_m:", result["T_ee_camera"]["translation_m"])
    print("T_ee_camera rotation_quat_xyzw:", result["T_ee_camera"]["rotation_quat_xyzw"])
    print("Consistency:", json.dumps(result["consistency_check"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
