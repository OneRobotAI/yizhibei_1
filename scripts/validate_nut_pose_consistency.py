#!/usr/bin/env python3
"""Compare fixed-object base-frame positions from several detection runs."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np


def load_result(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if data.get("status") != "ok":
        raise ValueError(f"{path}: detection status is not ok")
    aggregate = data.get("aggregate", {})
    if "position_base_median_m" not in aggregate:
        raise ValueError(f"{path}: no base-frame position; run detection without --camera-only")
    return data


def compare_results(paths: list[Path]) -> dict:
    results = [load_result(path) for path in paths]
    positions = np.asarray(
        [result["aggregate"]["position_base_median_m"] for result in results], dtype=np.float64
    )
    center = np.mean(positions, axis=0)
    errors = np.linalg.norm(positions - center, axis=1)
    pairs = []
    for left, right in combinations(range(len(paths)), 2):
        delta = positions[right] - positions[left]
        pairs.append(
            {
                "left": str(paths[left]),
                "right": str(paths[right]),
                "delta_mm": (delta * 1000.0).tolist(),
                "distance_mm": float(np.linalg.norm(delta) * 1000.0),
            }
        )
    return {
        "positions_m": positions.tolist(),
        "mean_position_m": center.tolist(),
        "axis_range_mm": ((np.max(positions, axis=0) - np.min(positions, axis=0)) * 1000.0).tolist(),
        "distance_to_mean_mm": (errors * 1000.0).tolist(),
        "max_distance_to_mean_mm": float(np.max(errors) * 1000.0),
        "max_pairwise_distance_mm": max((pair["distance_mm"] for pair in pairs), default=0.0),
        "pairs": pairs,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path, help="Two or more detection result.json files.")
    parser.add_argument(
        "--max-pairwise-mm",
        type=float,
        default=15.0,
        help="Provisional acceptance limit for a fixed object; default: 15 mm.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.results) < 2:
        raise SystemExit("Provide at least two result.json files captured from different camera poses.")
    if args.max_pairwise_mm <= 0:
        raise SystemExit("--max-pairwise-mm must be positive.")

    report = compare_results(args.results)
    print("Fixed-object base-frame consistency")
    for path, position, error in zip(
        args.results, report["positions_m"], report["distance_to_mean_mm"], strict=True
    ):
        xyz = ", ".join(f"{value:.6f}" for value in position)
        print(f"  {path}: [{xyz}] m, distance to mean={error:.2f} mm")
    ranges = ", ".join(f"{value:.2f}" for value in report["axis_range_mm"])
    print(f"axis range xyz: [{ranges}] mm")
    print(f"max pairwise distance: {report['max_pairwise_distance_mm']:.2f} mm")

    if report["max_pairwise_distance_mm"] <= args.max_pairwise_mm:
        print(f"PASS: <= {args.max_pairwise_mm:.2f} mm provisional limit")
        return
    raise SystemExit(f"FAIL: exceeds {args.max_pairwise_mm:.2f} mm provisional limit")


if __name__ == "__main__":
    main()
