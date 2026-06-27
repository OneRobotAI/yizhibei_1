import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


SCRIPT = Path(__file__).parents[1] / "scripts" / "move_pointer_above_nut.py"
SPEC = importlib.util.spec_from_file_location("move_pointer_above_nut", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def pose(xyz, quat=(0.0, 0.0, 0.0, 1.0)):
    return SimpleNamespace(
        pose=SimpleNamespace(
            position=SimpleNamespace(x=xyz[0], y=xyz[1], z=xyz[2]),
            orientation=SimpleNamespace(x=quat[0], y=quat[1], z=quat[2], w=quat[3]),
        )
    )


def test_plan_places_vertical_pointer_tip_at_hover_target():
    plan = MODULE.make_hover_plan(
        np.array([0.7, -0.1, -0.43]),
        pose([0.55, -0.18, 0.0]),
        tip_length_m=0.18,
        tip_axis_ee=np.array([0.0, 0.0, -1.0]),
        hover_m=0.15,
    )

    np.testing.assert_allclose(plan.hover_tip_m, [0.7, -0.1, -0.28])
    np.testing.assert_allclose(plan.hover_ee_m, [0.7, -0.1, -0.10])
    assert plan.pointer_down_tilt_deg == 0.0


def test_plan_uses_sdk_native_euler_when_provided():
    sdk_euler = (0.7, -0.2, 0.1)
    plan = MODULE.make_hover_plan(
        np.array([0.7, -0.1, -0.43]),
        pose([0.55, -0.18, 0.0]),
        tip_length_m=0.18,
        tip_axis_ee=np.array([0.0, 0.0, -1.0]),
        hover_m=0.15,
        sdk_euler_xyz_rad=sdk_euler,
    )

    assert plan.euler_xyz_rad == sdk_euler


def test_load_object_positions_averages_results(tmp_path):
    paths = []
    for index, point in enumerate(([0.7, -0.1, -0.43], [0.704, -0.1, -0.43])):
        path = tmp_path / f"{index}.json"
        path.write_text(
            json.dumps(
                {
                    "status": "ok",
                    "aggregate": {
                        "position_base_median_m": point,
                        "position_base_std_m": [0.001, 0.002, 0.001],
                    },
                }
            ),
            encoding="utf-8",
        )
        paths.append(path)

    center, spread, frame_std = MODULE.load_object_positions(paths)
    np.testing.assert_allclose(center, [0.702, -0.1, -0.43])
    assert abs(spread - 0.004) < 1e-12
    assert abs(frame_std - 0.002) < 1e-12


def write_detection_result(path, base, camera=(0.1, 0.2, 0.3)):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "status": "ok",
                "aggregate": {
                    "position_base_median_m": list(base),
                    "position_base_std_m": [0.001, 0.001, 0.001],
                    "position_camera_median_m": list(camera),
                    "position_camera_std_m": [0.001, 0.001, 0.001],
                },
                "representative_frame": {
                    "contour_direction_yaw_base_deg": 12.0,
                    "angle_image_deg": 30.0,
                },
            }
        ),
        encoding="utf-8",
    )


def test_latest_result_paths_uses_latest_usable_results(tmp_path):
    write_detection_result(tmp_path / "dark_nut_20260627_120000" / "result.json", [1, 0, 0])
    write_detection_result(tmp_path / "dark_nut_20260627_130000" / "result.json", [2, 0, 0])
    write_detection_result(tmp_path / "dark_nut_20260627_140000" / "result.json", [3, 0, 0])
    write_detection_result(tmp_path / "dark_nut_20260627_150000" / "result.json", [4, 0, 0])

    paths = MODULE.latest_result_paths(tmp_path, 3)

    assert [path.parent.name for path in paths] == [
        "dark_nut_20260627_130000",
        "dark_nut_20260627_140000",
        "dark_nut_20260627_150000",
    ]


def test_manual_pose_report_uses_median_and_pairwise_spread(tmp_path):
    paths = []
    for index, base in enumerate(([0.5, -0.1, -0.4], [0.504, -0.1, -0.4], [0.508, -0.1, -0.4])):
        path = tmp_path / f"dark_nut_20260627_12{index:02d}00" / "result.json"
        write_detection_result(path, base)
        paths.append(path)

    report = MODULE.build_manual_pose_report(paths)

    np.testing.assert_allclose(report["base_median"], [0.504, -0.1, -0.4])
    assert abs(report["max_pairwise_m"] - 0.008) < 1e-12
    assert report["yaw_base_median_deg"] == 12.0


def test_tilted_pointer_requires_explicit_mode_and_high_hover():
    plan = MODULE.make_hover_plan(
        np.array([0.7, -0.1, -0.43]),
        pose([0.55, -0.18, 0.0], quat=(0.0, 0.342, 0.0, 0.940)),
        tip_length_m=0.18,
        tip_axis_ee=np.array([0.0, 0.0, -1.0]),
        hover_m=0.15,
    )
    args = SimpleNamespace(
        max_detection_spread_mm=15.0,
        max_frame_std_mm=3.0,
        max_tip_tilt_deg=15.0,
        allow_tilted_pointer=False,
        max_allowed_tilt_deg=45.0,
        hover=0.15,
        max_transfer_distance=0.30,
        max_vertical_descent=0.30,
    )
    assert any("allow-tilted-pointer" in item for item in MODULE.validate_plan(plan, args, 0.004, 0.001))
    args.allow_tilted_pointer = True
    assert MODULE.validate_plan(plan, args, 0.004, 0.001) == []


def test_nearly_straight_elbow_blocks_outward_extension():
    plan = MODULE.make_hover_plan(
        np.array([0.645, -0.043, -0.439]),
        pose([0.530, -0.173, -0.100], quat=(0.0, 0.0, 0.0, 1.0)),
        tip_length_m=0.18,
        tip_axis_ee=np.array([0.0, 0.0, -1.0]),
        hover_m=0.18,
    )
    joints = SimpleNamespace(
        name=["Right_Elbow_Pitch_Joint"],
        position=[0.10],
    )

    problems, elbow_angle, outward_extension = MODULE.validate_reach_margin(plan, joints)

    assert elbow_angle == 0.10
    assert outward_extension > 0.01
    assert any("nearly straight" in problem for problem in problems)


def test_nearly_straight_elbow_blocks_lateral_transfer():
    plan = MODULE.make_hover_plan(
        np.array([0.533, -0.026, -0.446]),
        pose([0.509, -0.160, -0.098]),
        tip_length_m=0.18,
        tip_axis_ee=np.array([0.0, 0.0, -1.0]),
        hover_m=0.18,
    )
    joints = SimpleNamespace(
        name=["Right_Elbow_Pitch_Joint"],
        position=[0.10],
    )

    problems, _, outward_extension = MODULE.validate_reach_margin(plan, joints)

    assert outward_extension < 0.01
    assert any("horizontal Cartesian motion" in problem for problem in problems)


def test_nearly_straight_elbow_allows_clear_inward_retraction():
    plan = MODULE.make_hover_plan(
        np.array([0.470, -0.060, -0.446]),
        pose([0.509, -0.160, -0.098]),
        tip_length_m=0.18,
        tip_axis_ee=np.array([0.0, 0.0, -1.0]),
        hover_m=0.18,
    )
    joints = SimpleNamespace(
        name=["Right_Elbow_Pitch_Joint"],
        position=[0.10],
    )

    problems, _, outward_extension = MODULE.validate_reach_margin(plan, joints)

    assert outward_extension < -0.02
    assert problems == []


def test_single_stage_target_with_vertical_motion_avoids_same_height_guard():
    plan = MODULE.make_hover_plan(
        np.array([0.549, -0.006, -0.446]),
        pose([0.509, -0.160, -0.098]),
        tip_length_m=0.18,
        tip_axis_ee=np.array([0.0, 0.0, -1.0]),
        hover_m=0.18,
    )
    joints = SimpleNamespace(
        name=["Right_Elbow_Pitch_Joint"],
        position=[0.10],
    )

    problems, _, _ = MODULE.validate_reach_margin(plan, joints, plan.hover_ee_m)

    assert abs(plan.hover_ee_m[2] - plan.current_ee_m[2]) > 0.01
    assert problems == []


def test_single_stage_allows_upward_move_to_safe_hover():
    plan = MODULE.make_hover_plan(
        np.array([0.524, -0.129, -0.458]),
        pose([0.481, -0.180, -0.151]),
        tip_length_m=0.18,
        tip_axis_ee=np.array([0.0, 0.0, -1.0]),
        hover_m=0.18,
    )
    args = SimpleNamespace(
        max_detection_spread_mm=15.0,
        max_frame_std_mm=3.0,
        max_tip_tilt_deg=15.0,
        allow_tilted_pointer=False,
        max_allowed_tilt_deg=45.0,
        hover=0.18,
        max_transfer_distance=0.30,
        max_vertical_descent=0.30,
        single_stage=True,
    )

    assert plan.hover_tip_m[2] > plan.current_tip_m[2]
    assert MODULE.validate_plan(plan, args, 0.004, 0.001) == []


def test_interpolated_pose_targets_include_final_hover():
    start = np.array([0.48, -0.18, -0.15])
    stop = np.array([0.54, -0.20, -0.11])

    targets = MODULE.interpolated_pose_targets(start, stop, 4)

    assert len(targets) == 4
    np.testing.assert_allclose(targets[0], [0.495, -0.185, -0.14])
    np.testing.assert_allclose(targets[-1], stop)
