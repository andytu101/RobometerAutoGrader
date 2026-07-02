#!/usr/bin/env python3
"""Run ablation matrix and aggregate benchmark results."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent.parent

GRADERS = [
    "robometer_baseline",
    "robometer",
    "gemini_vlm",
    "hybrid_gated",
    "hybrid_arbiter",
    "hybrid_fusion",
]

GEMINI_GRADERS = {"gemini_vlm", "hybrid_gated", "hybrid_arbiter", "hybrid_fusion"}


def run_grader(
    grader: str,
    suite: str,
    out_root: Path,
    eval_server_url: str,
    extra_args: list[str],
) -> int:
    out_dir = out_root / grader
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "autograder.py"),
        "--suite",
        suite,
        "--grader",
        grader,
        "--out",
        str(out_dir),
        "--eval-server-url",
        eval_server_url,
        *extra_args,
    ]
    print(f"\n>>> Running: {' '.join(cmd)}")
    return subprocess.call(cmd)


def evaluate_all(out_root: Path, ground_truth: Path) -> None:
    for grader in GRADERS:
        results_dir = out_root / grader
        if not results_dir.is_dir():
            continue
        cmd = [
            sys.executable,
            str(SCRIPT_DIR / "benchmark" / "evaluate.py"),
            "--results-dir",
            str(results_dir),
            "--ground-truth",
            str(ground_truth),
            "--grader",
            grader,
        ]
        subprocess.call(cmd)


def write_error_analysis(out_root: Path, ground_truth: Path) -> None:
    sys.path.insert(0, str(SCRIPT_DIR))
    from benchmark.evaluate import (
        categorize_errors,
        compare_to_human,
        load_ground_truth,
        load_scores_from_results_csv,
    )

    errors_dir = out_root / "errors"
    errors_dir.mkdir(parents=True, exist_ok=True)
    gt = load_ground_truth(ground_truth)
    lines = ["# Error analysis by grader\n"]

    for grader in GRADERS:
        results_dir = out_root / grader
        if not (results_dir / "results.csv").is_file():
            continue
        try:
            scores = load_scores_from_results_csv(results_dir, grader)
            result = compare_to_human(scores, gt, grader)
        except FileNotFoundError:
            continue
        cats = categorize_errors(result)
        lines.append(f"\n## {grader}\n")
        lines.append(f"- exact: {result.get('exact', 0)}/{result.get('n', 0)}")
        lines.append(f"- MAE: {result.get('mae', 0):.3f}\n")
        if cats:
            lines.append("| episode | category | human | pred | task |")
            lines.append("|---:|---|---:|---:|---|")
            for row in result["paired"]:
                ep = row["episode"]
                if ep not in cats:
                    continue
                lines.append(
                    f"| {ep} | {cats[ep]} | {row['human_score']:.2f} | "
                    f"{row['pred_score']:.2f} | {row['task']} |"
                )
        else:
            lines.append("_No mismatches._\n")

    out_path = errors_dir / "ablation_errors.md"
    out_path.write_text("\n".join(lines))
    print(f"Error analysis written to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run grader ablation matrix.")
    parser.add_argument("--suite", default="language_following_easy")
    parser.add_argument("--out-root", default=str(SCRIPT_DIR / "results" / "ablations"))
    parser.add_argument("--eval-server-url", default="http://localhost:8000")
    parser.add_argument(
        "--ground-truth",
        default=str(SCRIPT_DIR / "ground_truth" / "language_following_easy_v2.csv"),
    )
    parser.add_argument("--graders", nargs="*", default=GRADERS)
    parser.add_argument("--eval-only", action="store_true", help="Only evaluate existing results.")
    parser.add_argument("--skip-gemini", action="store_true", help="Skip graders requiring Gemini API.")
    parser.add_argument("--extra-args", nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args()

    out_root = Path(args.out_root).expanduser()
    ground_truth = Path(args.ground_truth).expanduser()

    if not args.eval_only:
        for grader in args.graders:
            if args.skip_gemini and grader in GEMINI_GRADERS:
                print(f"Skipping {grader} (--skip-gemini)")
                continue
            rc = run_grader(grader, args.suite, out_root, args.eval_server_url, args.extra_args)
            if rc != 0:
                print(f"WARNING: {grader} exited with code {rc}", file=sys.stderr)

    evaluate_all(out_root, ground_truth)
    write_error_analysis(out_root, ground_truth)


if __name__ == "__main__":
    main()
