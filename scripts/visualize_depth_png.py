#!/usr/bin/env python3
"""Convert raw 16-bit depth PNG files into viewable 8-bit images."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def normalize_depth(depth: np.ndarray, max_depth: float | None) -> np.ndarray:
    valid = depth > 0
    if not np.any(valid):
        return np.zeros(depth.shape, dtype=np.uint8)

    if max_depth is None:
        low = float(np.percentile(depth[valid], 1))
        high = float(np.percentile(depth[valid], 99))
    else:
        low = 0.0
        high = max_depth

    if high <= low:
        high = float(depth[valid].max())
        low = float(depth[valid].min())
    if high <= low:
        return np.zeros(depth.shape, dtype=np.uint8)

    clipped = np.clip(depth.astype(np.float32), low, high)
    normalized = ((clipped - low) / (high - low) * 255.0).astype(np.uint8)
    normalized[~valid] = 0
    return normalized


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="depth_images")
    parser.add_argument("--output-dir", default="depth_images_vis")
    parser.add_argument(
        "--max-depth",
        type=float,
        default=None,
        help="Fixed max depth for visualization, in the same unit as the PNG values. "
        "Omit to use per-image 1-99 percentile stretching.",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    gray_dir = output_dir / "gray"
    color_dir = output_dir / "color"
    gray_dir.mkdir(parents=True, exist_ok=True)
    color_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(input_dir.glob("*.png"))
    if not files:
        raise SystemExit(f"No PNG files found in {input_dir}")

    for path in files:
        depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if depth is None:
            print(f"skip unreadable file: {path}")
            continue
        if depth.dtype != np.uint16:
            print(f"skip non-16-bit file: {path} ({depth.dtype})")
            continue

        vis = normalize_depth(depth, args.max_depth)
        color = cv2.applyColorMap(vis, cv2.COLORMAP_JET)
        color[depth == 0] = (0, 0, 0)

        gray_path = gray_dir / path.name
        color_path = color_dir / path.name
        cv2.imwrite(str(gray_path), vis)
        cv2.imwrite(str(color_path), color)

        valid = depth[depth > 0]
        print(
            f"{path.name}: min={int(depth.min())} max={int(depth.max())} "
            f"nonzero={valid.size / depth.size * 100:.1f}% "
            f"median_nonzero={int(np.median(valid)) if valid.size else 'n/a'} "
            f"-> {gray_path}, {color_path}"
        )


if __name__ == "__main__":
    main()
