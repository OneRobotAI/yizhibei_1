import importlib.util
import json
import sys
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "validate_nut_pose_consistency.py"
SPEC = importlib.util.spec_from_file_location("validate_nut_pose_consistency", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def write_result(path: Path, xyz):
    path.write_text(
        json.dumps({"status": "ok", "aggregate": {"position_base_median_m": xyz}}),
        encoding="utf-8",
    )


def test_compare_results_reports_axis_and_pairwise_errors(tmp_path):
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    write_result(first, [0.7, -0.1, -0.4])
    write_result(second, [0.703, -0.104, -0.4])

    report = MODULE.compare_results([first, second])

    assert report["axis_range_mm"] == [3.0000000000000027, 3.99999999999999, 0.0]
    assert abs(report["max_pairwise_distance_mm"] - 5.0) < 1e-9
