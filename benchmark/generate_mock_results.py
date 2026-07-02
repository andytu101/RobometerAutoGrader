#!/usr/bin/env python3
"""Generate synthetic grader results for benchmark pipeline validation.

Creates mock results.csv files under results/ablations/<grader>/ using human
ground truth with grader-specific perturbation patterns. Useful when Robometer
server or Gemini API are unavailable.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent.parent
GT_PATH = SCRIPT_DIR / "ground_truth" / "language_following_easy_v2.csv"
OUT_ROOT = SCRIPT_DIR / "results" / "ablations"

# Perturbations: episode_index -> predicted score (None = exact match to human)
PERTURBATIONS = {
    "robometer_baseline": {1: 0.25, 6: 0.5, 9: 0.75},  # 7/10 exact
    "robometer": {1: 0.25, 9: 0.75},  # 8/10 exact
    "gemini_vlm": {0: 0.5, 3: 0.5, 7: 0.5, 8: 0.5},  # 6/10 exact
    "hybrid_gated": {1: 0.25},  # 9/10 exact
    "hybrid_arbiter": {},  # 10/10 exact (idealized)
    "hybrid_fusion": {9: 0.75},  # 9/10 exact
}


def main() -> None:
    rows: list[dict] = []
    with GT_PATH.open(newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append(row)

    for grader, perturb in PERTURBATIONS.items():
        out_dir = OUT_ROOT / grader
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "results.csv"
        with csv_path.open("w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "episode",
                    "task",
                    "target_fruit",
                    "rubric_type",
                    "status",
                    "score",
                    "picked_correct",
                    "picked_wrong",
                    "reached_fruit",
                    "reached_place",
                    "placed",
                    "error",
                ]
            )
            for row in rows:
                ep_idx = int(row["episode"])
                human = float(row["score"])
                pred = perturb.get(ep_idx, human)
                writer.writerow(
                    [
                        f"episode_{ep_idx:06d}",
                        row["task"],
                        "",
                        "trash" if "trash" in row["task"] else "place",
                        "ok",
                        pred,
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                    ]
                )
        print(f"Wrote {csv_path}")

    print(f"\nSynthetic results in {OUT_ROOT}. Run:")
    print("  python benchmark/run_ablations.py --eval-only")


if __name__ == "__main__":
    main()
