#!/usr/bin/env python3
"""Smoke test a Gemini2 camera through pyorbbecsdk."""

from __future__ import annotations

import argparse
import statistics
import time

try:
    import numpy as np
except Exception as exc:  # pragma: no cover - runtime dependency check
    raise SystemExit("Missing numpy. Install it in the Python SDK environment.") from exc

try:
    from pyorbbecsdk import Config, OBSensorType, Pipeline
except Exception as exc:  # pragma: no cover - runtime dependency check
    raise SystemExit(
        "Missing pyorbbecsdk. Build/install the Orbbec Python SDK first, "
        "then run this script inside that environment."
    ) from exc


def enable_default_stream(config: Config, pipeline: Pipeline, sensor_type: OBSensorType) -> bool:
    try:
        profiles = pipeline.get_stream_profile_list(sensor_type)
        profile = profiles.get_default_video_stream_profile()
        config.enable_stream(profile)
        return True
    except Exception as exc:
        print(f"Could not enable {sensor_type}: {exc}")
        return False


def depth_median_m(depth_frame) -> float | None:
    if depth_frame is None:
        return None

    width = depth_frame.get_width()
    height = depth_frame.get_height()
    scale = depth_frame.get_depth_scale()
    data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).reshape(height, width)
    values = data[data > 0]
    if values.size == 0:
        return None
    return float(np.median(values)) * float(scale)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--timeout-ms", type=int, default=1000)
    args = parser.parse_args()

    try:
        pipeline = Pipeline()
    except RuntimeError as exc:
        if "openUsbDevice failed" in str(exc):
            raise SystemExit(
                "Failed to open the Orbbec USB device.\n"
                "\n"
                "Most likely causes:\n"
                "  1. Linux udev rules are not installed or have not taken effect.\n"
                "  2. The camera is already opened by ROS2, Orbbec Viewer, or another Python process.\n"
                "  3. The camera is not detected by USB, or the cable/port is unstable.\n"
                "\n"
                "Try:\n"
                "  cd third_party/pyorbbecsdk\n"
                "  sudo python3 scripts/env_setup/setup_env.py\n"
                "  sudo udevadm control --reload-rules\n"
                "  sudo udevadm trigger\n"
                "\n"
                "Then unplug and replug the camera, close other camera processes, and run:\n"
                "  python third_party/pyorbbecsdk/examples/beginner/01_hello_camera.py\n"
            ) from exc
        raise
    config = Config()

    color_enabled = enable_default_stream(config, pipeline, OBSensorType.COLOR_SENSOR)
    depth_enabled = enable_default_stream(config, pipeline, OBSensorType.DEPTH_SENSOR)
    if not color_enabled and not depth_enabled:
        raise SystemExit("No color or depth stream could be enabled.")

    pipeline.start(config)
    print("Pipeline started. Waiting for frames...")

    start = time.monotonic()
    color_count = 0
    depth_count = 0
    depth_medians: list[float] = []

    try:
        while time.monotonic() - start < args.seconds:
            frames = pipeline.wait_for_frames(args.timeout_ms)
            if frames is None:
                print("No frames received before timeout.")
                continue

            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()

            if color_frame is not None:
                color_count += 1
                print(
                    f"color frame {color_count}: "
                    f"{color_frame.get_width()}x{color_frame.get_height()} "
                    f"format={color_frame.get_format()}"
                )

            median_m = depth_median_m(depth_frame)
            if depth_frame is not None:
                depth_count += 1
                if median_m is not None:
                    depth_medians.append(median_m)
                print(
                    f"depth frame {depth_count}: "
                    f"{depth_frame.get_width()}x{depth_frame.get_height()} "
                    f"format={depth_frame.get_format()} "
                    f"median={median_m:.3f} m" if median_m is not None else "median=-"
                )

            time.sleep(0.2)
    finally:
        pipeline.stop()

    elapsed = max(time.monotonic() - start, 1e-6)
    print("Summary:")
    print(f"  color: {color_count} frames, {color_count / elapsed:.1f} Hz")
    print(f"  depth: {depth_count} frames, {depth_count / elapsed:.1f} Hz")
    if depth_medians:
        print(f"  depth median: {statistics.median(depth_medians):.3f} m")

    if color_count == 0 or depth_count == 0:
        raise SystemExit("FAIL: expected both color and depth frames.")
    print("PASS: Gemini2 color and depth frames are readable.")


if __name__ == "__main__":
    main()
