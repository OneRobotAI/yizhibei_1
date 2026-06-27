import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np


SCRIPT = Path(__file__).parents[1] / "scripts" / "detect_dark_nut_pose.py"
SPEC = importlib.util.spec_from_file_location("detect_dark_nut_pose", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_segment_selects_hex_nut_over_gray_stains_and_border_region():
    height, width = 480, 640
    bgr = np.full((height, width, 3), 238, dtype=np.uint8)
    depth = np.full((height, width), 0.75, dtype=np.float32)

    bgr[430:, :] = 70
    cv2.circle(bgr, (100, 100), 8, (80, 80, 80), cv2.FILLED)
    center = (350, 235)
    outer = cv2.ellipse2Poly(center, (48, 48), 0, 0, 360, 60)
    cv2.fillConvexPoly(bgr, outer, (25, 25, 25))
    cv2.circle(bgr, center, 17, (238, 238, 238), cv2.FILLED)
    cv2.fillConvexPoly(depth, outer, 0.69)
    cv2.circle(depth, center, 17, 0.75, cv2.FILLED)

    k = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    result = MODULE.segment_dark_object(
        bgr,
        depth,
        k,
        np.empty((0, 1)),
        max_gray=100,
        min_area=200,
        max_area_fraction=0.15,
        roi=(0.0, 0.0, 1.0, 1.0),
        morphology_size=5,
        min_depth_m=0.1,
        max_depth_m=2.0,
    )

    assert np.linalg.norm(np.asarray(result.center_uv) - np.asarray(center)) < 2.0
    assert result.hole_count >= 1
    assert result.depth_valid_ratio > 0.95
    assert abs(result.depth_median_m - 0.69) < 1e-5
    assert abs(result.position_camera_m[2] - 0.69) < 1e-5


def test_transform_point_uses_full_homogeneous_transform():
    transform = np.eye(4)
    transform[:3, 3] = [1.0, 2.0, 3.0]
    actual = MODULE.transform_point(transform, np.array([0.1, 0.2, 0.3]))
    np.testing.assert_allclose(actual, [1.1, 2.2, 3.3])


def test_parse_roi_rejects_reversed_bounds():
    try:
        MODULE.parse_roi("0.8,0,0.2,1")
    except Exception:
        return
    raise AssertionError("Expected invalid ROI to be rejected")
