#!/usr/bin/env python3
"""Capture aligned RGB-D frames and locate one dark nut on a light work surface.

This script is observation-only: it never sends robot motion or hand commands.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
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
        "Missing cv2. Deactivate conda and use the ROS system Python, or install python3-opencv."
    ) from exc


@dataclass
class Snapshot:
    color_msg: Image
    depth_msg: Image
    ee_pose_msg: PoseStamped | None
    rgb_depth_delta_sec: float
    image_pose_delta_sec: float | None


@dataclass
class Detection:
    mask: np.ndarray
    candidate_mask: np.ndarray
    contour: np.ndarray
    center_uv: tuple[float, float]
    area_px: float
    bbox_xywh: tuple[int, int, int, int]
    depth_valid_ratio: float
    depth_median_m: float
    position_camera_m: np.ndarray
    point_cloud_camera_m: np.ndarray
    point_cloud_uv_px: np.ndarray
    top_band_mask: np.ndarray


class DetectionError(RuntimeError):
    def __init__(
        self,
        message: str,
        candidate_mask: np.ndarray | None = None,
        debug: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.candidate_mask = candidate_mask
        self.debug = debug or {}


class RgbdCapture(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("dark_nut_pose_capture")
        self.args = args
        self.colors: deque[Image] = deque(maxlen=40)
        self.depths: deque[Image] = deque(maxlen=40)
        self.poses: deque[PoseStamped] = deque(maxlen=100)
        self.camera_info: CameraInfo | None = None

        self.create_subscription(Image, args.color_topic, self._on_color, 10)
        self.create_subscription(Image, args.depth_topic, self._on_depth, 10)
        self.create_subscription(CameraInfo, args.camera_info_topic, self._on_camera_info, 10)
        self.create_subscription(PoseStamped, args.ee_pose_topic, self._on_ee_pose, 10)

        self.get_logger().info("Observation-only nut detector started; no motion commands are sent.")
        self.get_logger().info(f"color:       {args.color_topic}")
        self.get_logger().info(f"depth:       {args.depth_topic}")
        self.get_logger().info(f"camera_info: {args.camera_info_topic}")
        self.get_logger().info(f"ee_pose:     {args.ee_pose_topic}")

    def _on_camera_info(self, msg: CameraInfo) -> None:
        self.camera_info = msg

    def _on_color(self, msg: Image) -> None:
        self.colors.append(msg)

    def _on_depth(self, msg: Image) -> None:
        self.depths.append(msg)

    def _on_ee_pose(self, msg: PoseStamped) -> None:
        self.poses.append(msg)

    def capture(self) -> tuple[list[Snapshot], CameraInfo]:
        deadline = None if self.args.timeout <= 0 else time.monotonic() + self.args.timeout
        snapshots: list[Snapshot] = []
        used_color_stamps: set[int] = set()

        while rclpy.ok() and (deadline is None or time.monotonic() < deadline):
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.camera_info is None or not self.colors or not self.depths:
                continue
            if not self.poses:
                continue

            color = self.colors[-1]
            color_stamp = stamp_ns(color)
            if color_stamp in used_color_stamps:
                continue
            depth = min(self.depths, key=lambda msg: abs(stamp_ns(msg) - color_stamp))
            rgb_depth_delta = abs(stamp_ns(depth) - color_stamp) / 1e9
            if rgb_depth_delta > self.args.max_sync_delta:
                continue

            pose = min(self.poses, key=lambda msg: abs(stamp_ns(msg) - color_stamp))
            pose_delta = abs(stamp_ns(pose) - color_stamp) / 1e9

            snapshots.append(
                Snapshot(
                    color_msg=color,
                    depth_msg=depth,
                    ee_pose_msg=pose,
                    rgb_depth_delta_sec=rgb_depth_delta,
                    image_pose_delta_sec=pose_delta,
                )
            )
            used_color_stamps.add(color_stamp)
            if len(snapshots) >= self.args.frames:
                return snapshots, self.camera_info

        missing = []
        if self.camera_info is None:
            missing.append("camera_info")
        if not self.colors:
            missing.append("color")
        if not self.depths:
            missing.append("depth")
        if not self.poses:
            missing.append("ee_pose")
        detail = f" Missing: {', '.join(missing)}." if missing else " Check timestamp synchronization."
        raise RuntimeError(
            f"Captured {len(snapshots)}/{self.args.frames} synchronized frames before timeout."
            + detail
        )


def stamp_ns(msg: Any) -> int:
    return int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)


def color_msg_to_bgr(msg: Image) -> np.ndarray:
    h, w = int(msg.height), int(msg.width)
    enc = msg.encoding.lower()
    channels = {"mono8": 1, "8uc1": 1, "bgr8": 3, "rgb8": 3, "bgra8": 4, "rgba8": 4}
    if enc not in channels:
        raise ValueError(f"Unsupported color encoding: {msg.encoding}")
    count = channels[enc]
    row = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, int(msg.step))
    arr = row[:, : w * count].reshape(h, w, count) if count > 1 else row[:, :w]
    if enc in ("mono8", "8uc1"):
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if enc == "rgb8":
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    if enc == "bgra8":
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    if enc == "rgba8":
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    return arr.copy()


def depth_msg_to_meters(msg: Image, depth_scale: float) -> tuple[np.ndarray, np.ndarray]:
    h, w = int(msg.height), int(msg.width)
    enc = msg.encoding.lower()
    if enc in ("16uc1", "mono16"):
        dtype = np.dtype(">u2" if msg.is_bigendian else "<u2")
        cols = int(msg.step) // dtype.itemsize
        raw = np.frombuffer(msg.data, dtype=dtype).reshape(h, cols)[:, :w].astype(np.uint16)
        return raw.astype(np.float32) * depth_scale, raw
    if enc == "32fc1":
        dtype = np.dtype(">f4" if msg.is_bigendian else "<f4")
        cols = int(msg.step) // dtype.itemsize
        raw = np.frombuffer(msg.data, dtype=dtype).reshape(h, cols)[:, :w].astype(np.float32)
        return raw, raw
    raise ValueError(f"Unsupported depth encoding: {msg.encoding}")


def scaled_camera_model(info: CameraInfo, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    if info.width <= 0 or info.height <= 0:
        raise ValueError("CameraInfo width and height must be positive.")
    sx = width / float(info.width)
    sy = height / float(info.height)
    k = np.asarray(info.k, dtype=np.float64).reshape(3, 3).copy()
    k[0, 0] *= sx
    k[0, 2] *= sx
    k[1, 1] *= sy
    k[1, 2] *= sy
    d = np.asarray(info.d, dtype=np.float64).reshape(-1, 1)
    return k, d


def parse_roi(text: str) -> tuple[float, float, float, float]:
    try:
        values = tuple(float(v.strip()) for v in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("ROI must be x0,y0,x1,y1 fractions.") from exc
    if len(values) != 4 or not (0 <= values[0] < values[2] <= 1 and 0 <= values[1] < values[3] <= 1):
        raise argparse.ArgumentTypeError("ROI must satisfy 0<=x0<x1<=1 and 0<=y0<y1<=1.")
    return values  # type: ignore[return-value]


def segment_dark_object(
    bgr: np.ndarray,
    depth_m: np.ndarray,
    k: np.ndarray,
    dist: np.ndarray,
    *,
    max_gray: int,
    min_area: float,
    max_area: float,
    roi: tuple[float, float, float, float],
    morphology_size: int,
    min_depth_m: float,
    max_depth_m: float,
) -> Detection:
    if bgr.shape[:2] != depth_m.shape:
        raise DetectionError(
            f"Color {bgr.shape[1]}x{bgr.shape[0]} and depth {depth_m.shape[1]}x{depth_m.shape[0]} "
            "sizes differ. Start the camera with depth_registration:=true."
        )
    h, w = depth_m.shape
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    candidate = cv2.inRange(gray, 0, max_gray)

    roi_mask = np.zeros_like(candidate)
    x0, y0, x1, y1 = roi
    rx0, ry0 = int(round(x0 * w)), int(round(y0 * h))
    rx1, ry1 = int(round(x1 * w)), int(round(y1 * h))
    roi_mask[ry0:ry1, rx0:rx1] = 255
    candidate = cv2.bitwise_and(candidate, roi_mask)

    kernel_size = max(1, morphology_size | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, kernel)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel)

    contours, hierarchy = cv2.findContours(candidate, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    debug: dict[str, Any] = {
        "image_size": [int(w), int(h)],
        "area_limits_px": [float(min_area), float(max_area)],
        "roi_px": [int(rx0), int(ry0), int(rx1), int(ry1)],
        "dark_pixels_after_morphology": int(np.count_nonzero(candidate)),
        "contour_count": int(len(contours)),
        "contours": [],
    }
    if not contours or hierarchy is None:
        raise DetectionError("No dark contour found.", candidate, debug)

    hierarchy = hierarchy[0]
    border_margin = max(2, kernel_size)
    valid_depth = np.isfinite(depth_m) & (depth_m >= min_depth_m) & (depth_m <= max_depth_m)
    choices: list[tuple[float, int, np.ndarray, float]] = []

    for index, contour in enumerate(contours):
        contour_debug: dict[str, Any] = {"index": int(index)}
        if hierarchy[index][3] != -1:
            contour_debug["reject_reason"] = "child_contour"
            debug["contours"].append(contour_debug)
            continue
        area = float(cv2.contourArea(contour))
        x, y, cw, ch = cv2.boundingRect(contour)
        contour_debug["area_px"] = area
        contour_debug["bbox_xywh"] = [int(x), int(y), int(cw), int(ch)]
        if area <= min_area or area >= max_area:
            contour_debug["reject_reason"] = "area_out_of_range"
            debug["contours"].append(contour_debug)
            continue
        if x <= rx0 + border_margin or y <= ry0 + border_margin:
            contour_debug["reject_reason"] = "touches_roi_border"
            debug["contours"].append(contour_debug)
            continue
        if x + cw >= rx1 - border_margin or y + ch >= ry1 - border_margin:
            contour_debug["reject_reason"] = "touches_roi_border"
            debug["contours"].append(contour_debug)
            continue

        object_mask = contour_mask_with_holes((h, w), contours, hierarchy, index)
        object_pixels = object_mask > 0
        depth_ratio = float(np.count_nonzero(valid_depth & object_pixels) / max(1, np.count_nonzero(object_pixels)))
        contour_debug["depth_valid_ratio"] = depth_ratio
        if depth_ratio <= 0.01:
            contour_debug["reject_reason"] = "too_few_valid_depth_pixels"
            debug["contours"].append(contour_debug)
            continue
        mean_gray = float(np.mean(gray[object_pixels]))
        darkness = max(0.0, (max_gray - mean_gray) / max(1.0, max_gray))
        score = area * (1.0 + 0.15 * darkness) * min(1.0, depth_ratio / 0.5)
        contour_debug["mean_gray"] = mean_gray
        contour_debug["score"] = score
        contour_debug["reject_reason"] = None
        debug["contours"].append(contour_debug)
        choices.append((score, index, object_mask, depth_ratio))

    if not choices:
        debug["kept_count"] = 0
        debug["largest_contours_by_area"] = sorted(
            debug["contours"],
            key=lambda item: float(item.get("area_px", 0.0)),
            reverse=True,
        )[:10]
        raise DetectionError(
            "Dark regions were found, but none passed area, border, ROI, and valid-depth filters.",
            candidate,
            debug,
        )

    _, index, mask, depth_ratio = max(choices, key=lambda item: item[0])
    contour = contours[index]
    area = float(cv2.contourArea(contour))
    moments = cv2.moments(mask, binaryImage=True)
    if moments["m00"] <= 0:
        raise DetectionError("Selected mask has zero area.", candidate)

    erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    inner_mask = cv2.erode(mask, erode_kernel)
    usable = (inner_mask > 0) & valid_depth
    if np.count_nonzero(usable) < 4:
        usable = (mask > 0) & valid_depth
    point_cloud_camera, point_cloud_uv_px = masked_points_camera_with_uv(usable, depth_m, k, dist)
    initial_center_uv = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])

    return Detection(
        mask=mask,
        candidate_mask=candidate,
        contour=contour,
        center_uv=initial_center_uv,
        area_px=area,
        bbox_xywh=tuple(int(v) for v in cv2.boundingRect(contour)),
        depth_valid_ratio=depth_ratio,
        depth_median_m=float(np.median(point_cloud_camera[:, 2])),
        position_camera_m=np.median(point_cloud_camera, axis=0),
        point_cloud_camera_m=point_cloud_camera,
        point_cloud_uv_px=point_cloud_uv_px,
        top_band_mask=np.zeros_like(mask),
    )


def contour_mask_with_holes(
    shape: tuple[int, int], contours: list[np.ndarray], hierarchy: np.ndarray, root: int
) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.drawContours(mask, contours, root, 255, cv2.FILLED)
    child = int(hierarchy[root][2])
    while child != -1:
        cv2.drawContours(mask, contours, child, 0, cv2.FILLED)
        child = int(hierarchy[child][0])
    return mask


def masked_points_camera_with_uv(
    usable: np.ndarray, depth_m: np.ndarray, k: np.ndarray, dist: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    vv, uu = np.nonzero(usable)
    if len(uu) < 4:
        raise DetectionError("Not enough valid depth pixels inside the selected mask.")
    uv_px = np.column_stack((uu, vv))
    normalized = cv2.undistortPoints(uv_px.astype(np.float64).reshape(-1, 1, 2), k, dist).reshape(-1, 2)
    z = depth_m[vv, uu].astype(np.float64)
    points = np.column_stack((normalized[:, 0] * z, normalized[:, 1] * z, z))
    return points, uv_px.astype(np.int32)


def quat_xyzw_to_matrix(quat: list[float]) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm <= 0:
        raise ValueError("Quaternion norm must be positive.")
    x, y, z, w = q / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def transform_from_pose(msg: PoseStamped) -> np.ndarray:
    p = msg.pose.position
    q = msg.pose.orientation
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = quat_xyzw_to_matrix([q.x, q.y, q.z, q.w])
    result[:3, 3] = [p.x, p.y, p.z]
    return result


def load_ee_camera_transform(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    values = data["T_ee_camera"]["homogeneous_matrix_row_major"]
    transform = np.asarray(values, dtype=np.float64).reshape(4, 4)
    return transform, data


def inverse_transform_point(transform: np.ndarray, point: np.ndarray) -> np.ndarray:
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    return rotation.T @ (np.asarray(point, dtype=np.float64) - translation)


def upright_highest_point_from_base_cloud(
    points_camera_m: np.ndarray,
    t_base_camera: np.ndarray,
    min_band_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rotation = t_base_camera[:3, :3]
    translation = t_base_camera[:3, 3]
    points_base = (rotation @ points_camera_m.T).T + translation
    z_values = points_base[:, 2]
    z_peak = float(np.max(z_values))
    z_limit = z_peak - min_band_m
    selected = z_values >= z_limit
    top_points = points_base[selected]
    if len(top_points) < 4:
        count = min(len(points_base), max(4, int(math.ceil(len(points_base) * 0.1))))
        selected = np.zeros(len(points_base), dtype=bool)
        selected[np.argsort(z_values)[-count:]] = True
        top_points = points_base[selected]
    top_base = np.mean(top_points, axis=0)
    return inverse_transform_point(t_base_camera, top_base), top_base, selected


def point_selection_mask(
    shape: tuple[int, int], uv_px: np.ndarray, selected: np.ndarray, dilation_size: int = 3
) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    selected_uv = uv_px[selected]
    if len(selected_uv) == 0:
        return mask
    uu = np.clip(selected_uv[:, 0], 0, shape[1] - 1)
    vv = np.clip(selected_uv[:, 1], 0, shape[0] - 1)
    mask[vv, uu] = 255
    if dilation_size > 1:
        kernel_size = dilation_size | 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        mask = cv2.dilate(mask, kernel)
    return mask


def point_selection_centroid_uv(uv_px: np.ndarray, selected: np.ndarray) -> tuple[float, float]:
    selected_uv = uv_px[selected]
    if len(selected_uv) == 0:
        raise DetectionError("Selected highest-point band has zero image pixels.")
    return (float(np.mean(selected_uv[:, 0])), float(np.mean(selected_uv[:, 1])))


def detection_record(
    detection: Detection,
    snapshot: Snapshot,
    t_ee_camera: np.ndarray,
    upright_top_min_band_m: float,
) -> dict[str, Any]:
    if snapshot.ee_pose_msg is None:
        raise DetectionError("No end-effector pose for camera-to-base point cloud transform.")

    t_base_ee = transform_from_pose(snapshot.ee_pose_msg)
    t_base_camera = t_base_ee @ t_ee_camera
    position_camera, position_base, top_selection = upright_highest_point_from_base_cloud(
        detection.point_cloud_camera_m,
        t_base_camera,
        upright_top_min_band_m,
    )
    detection.top_band_mask = point_selection_mask(
        detection.mask.shape,
        detection.point_cloud_uv_px,
        top_selection,
    )
    detection.center_uv = point_selection_centroid_uv(
        detection.point_cloud_uv_px,
        top_selection,
    )
    depth_median = float(position_camera[2])
    record: dict[str, Any] = {
        "camera_image_stamp_ns": stamp_ns(snapshot.color_msg),
        "rgb_depth_delta_sec": snapshot.rgb_depth_delta_sec,
        "image_pose_delta_sec": snapshot.image_pose_delta_sec,
        "mask": {
            "area_px": detection.area_px,
            "center_uv": list(detection.center_uv),
            "bbox_xywh": list(detection.bbox_xywh),
            "depth_valid_ratio": detection.depth_valid_ratio,
        },
        "position_camera_m": position_camera.tolist(),
        "depth_median_m": depth_median,
        "position_base_m": position_base.tolist(),
        "top_band": {
            "height_m": upright_top_min_band_m,
            "point_count": int(np.count_nonzero(top_selection)),
        },
        "T_base_ee": t_base_ee.reshape(-1).tolist(),
    }
    return record


def aggregate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    camera = np.asarray([record["position_camera_m"] for record in records], dtype=np.float64)
    result: dict[str, Any] = {
        "valid_frames": len(records),
        "position_camera_median_m": np.median(camera, axis=0).tolist(),
        "position_camera_std_m": np.std(camera, axis=0).tolist(),
    }
    base_values = [record["position_base_m"] for record in records if "position_base_m" in record]
    if base_values:
        base = np.asarray(base_values, dtype=np.float64)
        result["position_base_median_m"] = np.median(base, axis=0).tolist()
        result["position_base_std_m"] = np.std(base, axis=0).tolist()
    return result


def make_overlay(
    bgr: np.ndarray,
    detection: Detection,
    position_camera: list[float] | np.ndarray,
    position_base: list[float] | None,
) -> np.ndarray:
    result = bgr.copy()
    tint = np.zeros_like(result)
    tint[:, :, 1] = detection.mask
    result = cv2.addWeighted(result, 1.0, tint, 0.35, 0.0)
    top_tint = np.zeros_like(result)
    top_tint[:, :, 2] = detection.top_band_mask
    top_tint[:, :, 0] = detection.top_band_mask
    result = cv2.addWeighted(result, 1.0, top_tint, 0.65, 0.0)
    cv2.drawContours(result, [detection.contour], -1, (0, 255, 255), 2)
    center = tuple(int(round(v)) for v in detection.center_uv)
    cv2.drawMarker(result, center, (0, 0, 255), cv2.MARKER_CROSS, 22, 2)
    x, y, w, h = detection.bbox_xywh
    cv2.rectangle(result, (x, y), (x + w, y + h), (255, 0, 0), 2)
    camera = np.asarray(position_camera, dtype=np.float64)
    label = (
        f"camera xyz: {camera[0]:.3f}, "
        f"{camera[1]:.3f}, {camera[2]:.3f} m"
    )
    cv2.putText(result, label, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
    if position_base is not None:
        label = f"base xyz: {position_base[0]:.3f}, {position_base[1]:.3f}, {position_base[2]:.3f} m"
        cv2.putText(result, label, (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
    return result


def depth_visualization(depth_m: np.ndarray) -> np.ndarray:
    valid = np.isfinite(depth_m) & (depth_m > 0)
    image = np.zeros(depth_m.shape, dtype=np.uint8)
    if np.any(valid):
        low, high = np.percentile(depth_m[valid], [2, 98])
        if high <= low:
            high = low + 1e-3
        image[valid] = np.clip((depth_m[valid] - low) * 255.0 / (high - low), 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(image, cv2.COLORMAP_TURBO)
    colored[~valid] = 0
    return colored


def write_json(path: Path, value: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)
        file.write("\n")


def print_detection_debug(debug: dict[str, Any], limit: int = 8) -> None:
    if not debug:
        return
    print("Detection debug:")
    print(f"  area limits px: {debug.get('area_limits_px')}")
    print(f"  dark pixels:    {debug.get('dark_pixels_after_morphology')}")
    print(f"  contour count:  {debug.get('contour_count')}")
    contours = debug.get("largest_contours_by_area") or sorted(
        debug.get("contours", []),
        key=lambda item: float(item.get("area_px", 0.0)),
        reverse=True,
    )
    for item in contours[:limit]:
        print(
            "  contour "
            f"#{item.get('index')}: area={float(item.get('area_px', 0.0)):.1f}, "
            f"bbox={item.get('bbox_xywh')}, "
            f"depth={item.get('depth_valid_ratio')}, "
            f"reason={item.get('reject_reason')}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--color-topic", default="/camera/color/image_raw")
    parser.add_argument("--depth-topic", default="/camera/depth/image_raw")
    parser.add_argument("--camera-info-topic", default="/camera/color/camera_info")
    parser.add_argument("--ee-pose-topic", default="/robot1/right_arm/pose_states")
    parser.add_argument(
        "--calibration",
        default="calibration_data/auto_handeye_20260626_210112/T_ee_camera_park.json",
    )
    parser.add_argument("--output-root", default="detection_data")
    parser.add_argument("--frames", type=int, default=5, help="Number of frames used for repeatability statistics.")
    parser.add_argument("--timeout", type=float, default=0.0, help="Seconds to wait for synchronized frames; 0 waits forever.")
    parser.add_argument("--max-sync-delta", type=float, default=0.15)
    parser.add_argument("--depth-scale", type=float, default=0.001, help="Meters per unit for 16UC1 depth.")
    parser.add_argument("--max-gray", type=int, default=100, help="Pixels at or below this value are dark candidates.")
    parser.add_argument("--min-area", type=float, default=2000.0, help="Reject contours with area <= this many pixels.")
    parser.add_argument("--max-area", type=float, default=200000.0, help="Reject contours with area >= this many pixels.")
    parser.add_argument("--roi", type=parse_roi, default=parse_roi("0,0,1,1"), metavar="X0,Y0,X1,Y1")
    parser.add_argument("--morphology-size", type=int, default=5)
    parser.add_argument("--min-depth", type=float, default=0.10)
    parser.add_argument("--max-depth", type=float, default=2.0)
    parser.add_argument(
        "--upright-top-min-band-mm",
        type=float,
        default=8.0,
        help="Minimum base-Z thickness of the upright highest-point band.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.frames < 1:
        raise SystemExit("--frames must be at least 1.")
    if not math.isfinite(args.timeout):
        raise SystemExit("--timeout must be finite. Use 0 to wait forever.")
    if not 0 <= args.max_gray <= 255:
        raise SystemExit("--max-gray must be in [0, 255].")
    if args.min_area <= 0 or args.max_area <= args.min_area:
        raise SystemExit("Area limits must satisfy 0 < --min-area < --max-area.")
    if args.min_depth <= 0 or args.max_depth <= args.min_depth:
        raise SystemExit("Depth limits are invalid.")
    if args.upright_top_min_band_mm < 0:
        raise SystemExit("--upright-top-min-band-mm must be non-negative.")


def main() -> None:
    args = parse_args()
    validate_args(args)
    output_dir = Path(args.output_root) / time.strftime("dark_nut_%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=False)

    t_ee_camera, calibration_data = load_ee_camera_transform(Path(args.calibration))

    rclpy.init()
    node = RgbdCapture(args)
    try:
        snapshots, camera_info = node.capture()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    records: list[dict[str, Any]] = []
    products: list[tuple[Snapshot, Detection, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]] = []
    failures: list[str] = []
    failure_debugs: list[dict[str, Any]] = []
    last_failure: tuple[np.ndarray, np.ndarray, np.ndarray | None] | None = None

    for snapshot in snapshots:
        bgr = color_msg_to_bgr(snapshot.color_msg)
        depth_m, depth_raw = depth_msg_to_meters(snapshot.depth_msg, args.depth_scale)
        k, dist = scaled_camera_model(camera_info, bgr.shape[1], bgr.shape[0])
        try:
            detection = segment_dark_object(
                bgr,
                depth_m,
                k,
                dist,
                max_gray=args.max_gray,
                min_area=args.min_area,
                max_area=args.max_area,
                roi=args.roi,
                morphology_size=args.morphology_size,
                min_depth_m=args.min_depth,
                max_depth_m=args.max_depth,
            )
        except DetectionError as exc:
            failures.append(str(exc))
            failure_debugs.append({"message": str(exc), "debug": exc.debug})
            last_failure = (bgr, depth_raw, exc.candidate_mask)
            continue
        record = detection_record(
            detection,
            snapshot,
            t_ee_camera,
            args.upright_top_min_band_mm / 1000.0,
        )
        records.append(record)
        products.append((snapshot, detection, bgr, depth_m, depth_raw, record))

    config = {
        "created_time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "topics": {
            "color": args.color_topic,
            "depth": args.depth_topic,
            "camera_info": args.camera_info_topic,
            "ee_pose": args.ee_pose_topic,
        },
        "parameters": vars(args) | {"roi": list(args.roi)},
        "camera_info": {
            "width": camera_info.width,
            "height": camera_info.height,
            "k": list(camera_info.k),
            "d": list(camera_info.d),
            "distortion_model": camera_info.distortion_model,
        },
        "calibration_method": calibration_data.get("method"),
        "calibration_file": args.calibration,
        "failed_frames": failures,
        "debug_frames": failure_debugs,
    }

    if not records:
        if last_failure is not None:
            bgr, depth_raw, candidate = last_failure
            cv2.imwrite(str(output_dir / "rgb.png"), bgr)
            write_depth(output_dir / "depth_raw.png", depth_raw, args.depth_scale)
            if candidate is not None:
                cv2.imwrite(str(output_dir / "candidate_mask.png"), candidate)
        config["status"] = "no_detection"
        write_json(output_dir / "result.json", config)
        if failure_debugs:
            print_detection_debug(failure_debugs[-1].get("debug", {}))
        raise SystemExit(
            f"No valid nut mask found. Diagnostics: {output_dir}. "
            "Adjust --max-gray, --roi, --min-area, or --max-area after checking the saved images."
        )

    aggregate = aggregate_records(records)
    camera_median = np.asarray(aggregate["position_camera_median_m"])
    representative_index = int(
        np.argmin([np.linalg.norm(np.asarray(record["position_camera_m"]) - camera_median) for record in records])
    )
    _, detection, bgr, depth_m, depth_raw, record = products[representative_index]
    position_base = record.get("position_base_m")
    cv2.imwrite(str(output_dir / "rgb.png"), bgr)
    write_depth(output_dir / "depth_raw.png", depth_raw, args.depth_scale)
    cv2.imwrite(str(output_dir / "depth_vis.png"), depth_visualization(depth_m))
    cv2.imwrite(str(output_dir / "candidate_mask.png"), detection.candidate_mask)
    cv2.imwrite(str(output_dir / "mask.png"), detection.mask)
    cv2.imwrite(str(output_dir / "top_band_mask.png"), detection.top_band_mask)
    cv2.imwrite(
        str(output_dir / "overlay.png"),
        make_overlay(bgr, detection, record["position_camera_m"], position_base),
    )

    config["status"] = "ok"
    config["frames"] = records
    config["aggregate"] = aggregate
    config["representative_frame"] = record
    write_json(output_dir / "result.json", config)

    print(f"Detection saved to: {output_dir}")
    print("camera xyz median [m]:", format_vector(aggregate["position_camera_median_m"]))
    print("camera xyz std    [m]:", format_vector(aggregate["position_camera_std_m"]))
    if "position_base_median_m" in aggregate:
        print("base xyz median   [m]:", format_vector(aggregate["position_base_median_m"]))
        print("base xyz std      [m]:", format_vector(aggregate["position_base_std_m"]))
    print(
        f"mask area={detection.area_px:.0f}px, valid_depth={detection.depth_valid_ratio:.1%}, "
        f"top_band={args.upright_top_min_band_mm:.1f}mm"
    )
    print("Review rgb.png, mask.png, depth_vis.png, and overlay.png before using the coordinates.")


def write_depth(path: Path, depth_raw: np.ndarray, depth_scale: float) -> None:
    if depth_raw.dtype == np.uint16:
        cv2.imwrite(str(path), depth_raw)
        return
    depth_mm = np.zeros(depth_raw.shape, dtype=np.uint16)
    valid = np.isfinite(depth_raw) & (depth_raw > 0)
    depth_mm[valid] = np.clip(depth_raw[valid] / depth_scale, 0, np.iinfo(np.uint16).max).astype(np.uint16)
    cv2.imwrite(str(path), depth_mm)


def format_vector(values: list[float]) -> str:
    return "[" + ", ".join(f"{value:.6f}" for value in values) + "]"


if __name__ == "__main__":
    main()
