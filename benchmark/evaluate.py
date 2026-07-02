"""Unified benchmark evaluator for comparing graders to human ground truth."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent.parent
GROUND_TRUTH_DIR = SCRIPT_DIR / "ground_truth"
BENCHMARK_SUMMARY_PATH = SCRIPT_DIR / "benchmark" / "benchmark_summary.csv"


def load_ground_truth(path: Path) -> Dict[int, Dict[str, Any]]:
    ground_truth: Dict[int, Dict[str, Any]] = {}
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                ep = int(row["episode"])
                ground_truth[ep] = {
                    "score": float(row["score"]),
                    "task": row.get("task", "").strip(),
                }
            except (KeyError, ValueError):
                continue
    if not ground_truth:
        raise ValueError(f"No valid rows in ground truth: {path}")
    return ground_truth


def episode_index_from_id(episode_name: str) -> int:
    if episode_name.startswith("episode_"):
        return int(episode_name.split("_", 1)[1])
    return int(episode_name)


def load_scores_from_results_csv(
    results_dir: Path,
    grader_tag: str = "unknown",
) -> List[Dict[str, Any]]:
    csv_path = results_dir / "results.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"No results.csv in {results_dir}")

    rows: List[Dict[str, Any]] = []
    with csv_path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if row.get("status") == "error":
                continue
            score_key = "score" if "score" in row else "total"
            try:
                score = float(row[score_key])
            except (KeyError, ValueError):
                continue
            rows.append(
                {
                    "episode": row["episode"],
                    "episode_index": episode_index_from_id(row["episode"]),
                    "task": row.get("task", ""),
                    "score": score,
                    "grader": grader_tag,
                }
            )
    return rows


def load_scores_from_json_dir(
    results_dir: Path,
    grader_tag: str = "unknown",
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for json_path in sorted(results_dir.glob("*_score.json")):
        with json_path.open() as fh:
            data = json.load(fh)
        rows.append(
            {
                "episode": data["episode"],
                "episode_index": episode_index_from_id(data["episode"]),
                "task": data.get("task", ""),
                "score": float(data.get("total_awarded", 0.0)),
                "grader": data.get("grader", grader_tag),
            }
        )
    if not rows:
        raise FileNotFoundError(f"No *_score.json files in {results_dir}")
    return rows


def compare_to_human(
    scores: List[Dict[str, Any]],
    ground_truth: Dict[int, Dict[str, Any]],
    grader_tag: str,
) -> Dict[str, Any]:
    paired: List[Dict[str, Any]] = []
    for row in scores:
        ep_idx = row["episode_index"]
        if ep_idx not in ground_truth:
            continue
        human = ground_truth[ep_idx]["score"]
        pred = float(row["score"])
        delta = pred - human
        paired.append(
            {
                "episode": ep_idx,
                "task": row.get("task") or ground_truth[ep_idx].get("task", ""),
                "human_score": human,
                "pred_score": pred,
                "delta": delta,
                "match": abs(delta) < 1e-9,
                "grader": grader_tag,
            }
        )

    if not paired:
        return {"grader": grader_tag, "n": 0, "paired": [], "confusion": {}}

    n = len(paired)
    exact = sum(1 for p in paired if p["match"])
    mae = sum(abs(p["delta"]) for p in paired) / n
    over = sum(1 for p in paired if p["delta"] > 1e-9)
    under = sum(1 for p in paired if p["delta"] < -1e-9)
    mean_human = sum(p["human_score"] for p in paired) / n
    mean_pred = sum(p["pred_score"] for p in paired) / n

    confusion: Dict[str, int] = Counter(
        f"{p['human_score']:.2f}->{p['pred_score']:.2f}" for p in paired if not p["match"]
    )

    return {
        "grader": grader_tag,
        "n": n,
        "exact": exact,
        "exact_pct": exact / n,
        "mae": mae,
        "over_graded": over,
        "under_graded": under,
        "mean_human": mean_human,
        "mean_pred": mean_pred,
        "paired": paired,
        "confusion": dict(confusion),
    }


def write_eval_detail_csv(result: Dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "episode",
                "task",
                "human_score",
                "pred_score",
                "delta",
                "match",
                "grader",
            ],
        )
        writer.writeheader()
        for row in result["paired"]:
            writer.writerow(
                {
                    "episode": row["episode"],
                    "task": row["task"],
                    "human_score": row["human_score"],
                    "pred_score": row["pred_score"],
                    "delta": row["delta"],
                    "match": row["match"],
                    "grader": row["grader"],
                }
            )


def append_benchmark_summary(
    result: Dict[str, Any],
    summary_path: Path = BENCHMARK_SUMMARY_PATH,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "grader",
        "n",
        "exact",
        "exact_pct",
        "mae",
        "over_graded",
        "under_graded",
        "mean_human",
        "mean_pred",
        "gemini_calls_per_episode",
        "notes",
    ]
    row = {
        "grader": result["grader"],
        "n": result["n"],
        "exact": result["exact"],
        "exact_pct": f"{result['exact_pct']:.3f}",
        "mae": f"{result['mae']:.3f}",
        "over_graded": result["over_graded"],
        "under_graded": result["under_graded"],
        "mean_human": f"{result['mean_human']:.3f}",
        "mean_pred": f"{result['mean_pred']:.3f}",
        "gemini_calls_per_episode": "",
        "notes": "",
    }
    if extra:
        row.update(extra)

    exists = summary_path.is_file()
    with summary_path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def print_eval_report(result: Dict[str, Any]) -> None:
    if result["n"] == 0:
        print(f"\n[{result['grader']}] No overlapping episodes with ground truth.")
        return

    print("\n" + "=" * 96)
    print(f"BENCHMARK: {result['grader']}  (n={result['n']})")
    print(f"{'ep':>3}  {'human':>6}  {'pred':>6}  {'delta':>6}  match  task")
    print("-" * 96)
    for row in result["paired"]:
        flag = "ok" if row["match"] else ("OVER" if row["delta"] > 0 else "under")
        print(
            f"{row['episode']:>3}  {row['human_score']:>6.2f}  {row['pred_score']:>6.2f}  "
            f"{row['delta']:>+6.2f}  {flag:<5}  {row['task']}"
        )
    print("-" * 96)
    print(
        f"exact agreement: {result['exact']}/{result['n']} ({result['exact_pct']:.0%})   "
        f"MAE: {result['mae']:.3f}"
    )
    print(
        f"means -> human: {result['mean_human']:.3f}   pred: {result['mean_pred']:.3f}   "
        f"over: {result['over_graded']}   under: {result['under_graded']}"
    )
    if result["confusion"]:
        print("confusion (human->pred for mismatches):")
        for pair, count in sorted(result["confusion"].items()):
            print(f"  {pair}: {count}")
    print("=" * 96)


def categorize_errors(result: Dict[str, Any]) -> Dict[int, str]:
    """Heuristic error categories for research logging."""
    categories: Dict[int, str] = {}
    for row in result["paired"]:
        if row["match"]:
            continue
        delta = row["delta"]
        human = row["human_score"]
        pred = row["pred_score"]
        if pred > human:
            if human <= 0.25 and pred >= 0.5:
                categories[row["episode"]] = "threshold_spike_or_overreach"
            elif human == 0.75 and pred == 1.0:
                categories[row["episode"]] = "partial_place"
            else:
                categories[row["episode"]] = "over_scored"
        else:
            if human >= 0.75 and pred <= 0.5:
                categories[row["episode"]] = "reach_vs_pick_confusion"
            elif human == 1.0 and pred <= 0.25:
                categories[row["episode"]] = "fruit_id_error"
            else:
                categories[row["episode"]] = "under_scored"
    return categories


def evaluate_run(
    results_dir: Path,
    ground_truth_path: Path,
    grader_tag: str,
    *,
    write_detail: bool = True,
    append_summary: bool = True,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    ground_truth = load_ground_truth(ground_truth_path)
    try:
        scores = load_scores_from_results_csv(results_dir, grader_tag)
    except FileNotFoundError:
        scores = load_scores_from_json_dir(results_dir, grader_tag)

    result = compare_to_human(scores, ground_truth, grader_tag)
    print_eval_report(result)

    if write_detail and result["n"] > 0:
        write_eval_detail_csv(result, results_dir / "eval_vs_human.csv")
    if append_summary and result["n"] > 0:
        append_benchmark_summary(result, extra=extra)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate grader results against human ground truth.")
    parser.add_argument("--results-dir", type=str, required=True, help="Directory with results.csv or score JSONs.")
    parser.add_argument(
        "--ground-truth",
        type=str,
        default=str(GROUND_TRUTH_DIR / "language_following_easy_v2.csv"),
    )
    parser.add_argument("--grader", type=str, default="unknown", help="Grader tag for this run.")
    parser.add_argument("--no-summary", action="store_true", help="Do not append to benchmark_summary.csv.")
    args = parser.parse_args()

    evaluate_run(
        results_dir=Path(args.results_dir).expanduser(),
        ground_truth_path=Path(args.ground_truth).expanduser(),
        grader_tag=args.grader,
        append_summary=not args.no_summary,
    )


if __name__ == "__main__":
    main()
