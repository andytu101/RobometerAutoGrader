#!/usr/bin/env python3
"""Calibrate language probe thresholds against human ground truth.

Reads per-episode probe peaks from score JSON files (from a Robometer run)
and grid-searches thresholds to maximize exact agreement with human labels.

Usage:
    python calibration/calibrate.py \\
        --score-dir results/language_following_easy/ \\
        --ground-truth ground_truth/language_following_easy_v2.csv \\
        --out calibration/language_following_easy.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPT_DIR))

from graders.scoring import language_probe_booleans, score_language_levels  # noqa: E402


def load_ground_truth(path: Path) -> Dict[int, float]:
    gt: Dict[int, float] = {}
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            gt[int(row["episode"])] = float(row["score"])
    return gt


def load_probe_peaks(score_dir: Path) -> List[Dict[str, Any]]:
    episodes: List[Dict[str, Any]] = []
    for json_path in sorted(score_dir.glob("*_score.json")):
        with json_path.open() as fh:
            data = json.load(fh)
        if "probes" not in data:
            continue
        ep_name = data["episode"]
        ep_idx = int(ep_name.split("_")[-1]) if "_" in ep_name else int(ep_name)
        peaks = {
            probe_id: float(res.get("success_peak", 0.0))
            for probe_id, res in data["probes"].items()
        }
        episodes.append(
            {
                "episode_index": ep_idx,
                "rubric_type": data.get("rubric_type", "place"),
                "peaks": peaks,
            }
        )
    return episodes


def score_with_thresholds(
    episode: Dict[str, Any],
    thresholds: Dict[str, float],
    default: float = 0.12,
) -> float:
    probe_results = {
        pid: {"success_peak": peak} for pid, peak in episode["peaks"].items()
    }
    booleans = language_probe_booleans(probe_results, thresholds, default)
    return score_language_levels(rubric_type=episode["rubric_type"], **booleans)


def grid_search(
    episodes: List[Dict[str, Any]],
    ground_truth: Dict[int, float],
) -> Tuple[Dict[str, float], int, float]:
    reach_vals = [0.02, 0.03, 0.04, 0.05]
    other_vals = [0.08, 0.10, 0.12, 0.14, 0.16]
    probe_ids = [
        "reach_correct_fruit",
        "pick_correct_fruit",
        "pick_any_fruit",
        "reach_correct_place",
        "place_correct",
    ]

    best_thresholds: Dict[str, float] = {}
    best_exact = -1
    best_mae = float("inf")

    for combo in product(reach_vals, *[other_vals] * 4):
        thresholds = dict(zip(probe_ids, combo))
        exact = 0
        mae = 0.0
        n = 0
        for ep in episodes:
            idx = ep["episode_index"]
            if idx not in ground_truth:
                continue
            pred = score_with_thresholds(ep, thresholds)
            human = ground_truth[idx]
            n += 1
            if abs(pred - human) < 1e-9:
                exact += 1
            mae += abs(pred - human)
        if n == 0:
            continue
        mae /= n
        if exact > best_exact or (exact == best_exact and mae < best_mae):
            best_exact = exact
            best_mae = mae
            best_thresholds = thresholds

    return best_thresholds, best_exact, best_mae


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate Robometer probe thresholds.")
    parser.add_argument("--score-dir", type=str, required=True)
    parser.add_argument(
        "--ground-truth",
        type=str,
        default=str(SCRIPT_DIR / "ground_truth" / "language_following_easy_v2.csv"),
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(SCRIPT_DIR / "calibration" / "language_following_easy.json"),
    )
    args = parser.parse_args()

    score_dir = Path(args.score_dir).expanduser()
    gt_path = Path(args.ground_truth).expanduser()
    out_path = Path(args.out).expanduser()

    ground_truth = load_ground_truth(gt_path)
    episodes = load_probe_peaks(score_dir)
    if not episodes:
        print(
            f"No probe score JSONs found in {score_dir}. "
            "Run Robometer grading first; writing default calibration.",
            file=sys.stderr,
        )
        thresholds = {
            "reach_correct_fruit": 0.03,
            "pick_correct_fruit": 0.10,
            "pick_any_fruit": 0.10,
            "reach_correct_place": 0.10,
            "place_correct": 0.10,
        }
        best_exact, best_mae = 0, 0.0
    else:
        thresholds, best_exact, best_mae = grid_search(episodes, ground_truth)
        print(f"Calibrated on {len(episodes)} episodes: exact={best_exact} MAE={best_mae:.3f}")

    artifact = {
        "suite": "language_following_easy",
        "method": "grid_search",
        "probe_thresholds": thresholds,
        "calibration_exact": best_exact,
        "calibration_mae": best_mae,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fh:
        json.dump(artifact, fh, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
