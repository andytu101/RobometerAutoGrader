#!/usr/bin/env python3
"""Robometer autograder for robot rollout videos.

Grades a LeRobot-style dataset of episodes against a declarative YAML rubric
by querying a running Robometer (RBM) eval server. For each rubric criterion,
the grader sends the episode video plus a targeted sub-instruction and inspects
the model's per-frame success predictions.

Example (grade all episodes, overhead view):

    python autograder.py \
        --dataset /Users/ops/Downloads/pnp_toy_in_basket \
        --rubric rubrics/pick_and_place.yaml \
        --eval-server-url http://localhost:8000 \
        --out results/

Start the eval server on your GPU box first (see README.md), and optionally
tunnel it: ``ssh -L 8000:localhost:8000 user@gpubox``.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import yaml
except ImportError:  # pragma: no cover
    sys.exit("PyYAML is required. Install deps with: pip install -r requirements.txt")

import robometer_client as rc
from graders.base import GraderConfig, get_grader
from graders.scoring import score_language_levels


DEFAULT_DATASET = "/Users/ops/Downloads/pnp_toy_in_basket"
DEFAULT_VIEW = "observation.images.overhead"
SCRIPT_DIR = Path(__file__).resolve().parent
GROUND_TRUTH_DIR = SCRIPT_DIR / "ground_truth"
DEFAULT_CALIBRATION = SCRIPT_DIR / "calibration" / "language_following_easy.json"


# --------------------------------------------------------------------------- #
# Rubric + dataset helpers
# --------------------------------------------------------------------------- #
def resolve_rubric_path(path: str) -> Path:
    """Resolve rubric YAML relative to the autograder script directory."""
    p = Path(path).expanduser()
    if p.is_file():
        return p
    candidate = SCRIPT_DIR / p
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"Rubric not found: {path} (also tried {candidate})")


def load_rubric(path: str) -> Dict[str, Any]:
    rubric_path = resolve_rubric_path(path)
    with open(rubric_path, "r") as f:
        rubric = yaml.safe_load(f)
    if not rubric:
        raise ValueError(f"Rubric {path} is empty.")
    mode = rubric.get("grading_mode", "criteria")
    if mode != "language_levels" and "criteria" not in rubric:
        raise ValueError(f"Rubric {path} has no 'criteria'.")
    return rubric


def build_language_episode_spec(episode_index: int, prompt: str) -> Dict[str, Any]:
    """Parse a language instruction into episode grading fields."""
    normalized = prompt.strip().rstrip(".").lower()
    m = re.match(
        r"pick up the (.+?) and put it (on the pan|on the basket|in the trash)",
        normalized,
    )
    if not m:
        raise ValueError(f"Could not parse language task prompt: {prompt!r}")
    fruit = m.group(1).strip()
    dest = m.group(2)
    if dest == "on the pan":
        rubric_type, place_desc, placed_phrase = "place", "the pan", "on the pan"
    elif dest == "on the basket":
        rubric_type, place_desc, placed_phrase = "place", "the basket", "on the basket"
    else:
        rubric_type, place_desc, placed_phrase = "trash", "the trash can", "in the trash can"
    return {
        "episode": f"episode_{episode_index:06d}",
        "task": prompt.strip(),
        "fruit": fruit,
        "place_desc": place_desc,
        "placed_phrase": placed_phrase,
        "rubric_type": rubric_type,
    }


def _metadata_roots(dataset_dir: Path) -> List[Path]:
    """Candidate dataset roots that may contain meta/ (dataset dir and its parent)."""
    roots: List[Path] = []
    for candidate in (dataset_dir, dataset_dir.parent):
        if candidate not in roots:
            roots.append(candidate)
    return roots


def _prompt_from_tasks_field(
    tasks_field: Any,
    task_strings: Optional[Dict[int, str]] = None,
) -> str:
    if isinstance(tasks_field, (list, tuple)):
        if not tasks_field:
            raise ValueError("Empty tasks field in episode metadata.")
        first = tasks_field[0]
        if isinstance(first, str):
            return first
        if task_strings is not None:
            return task_strings[int(first)]
        raise ValueError(f"Task index {first!r} requires tasks.parquet lookup.")
    if isinstance(tasks_field, str):
        return tasks_field
    if task_strings is not None:
        return task_strings[int(tasks_field)]
    raise ValueError(f"Unsupported tasks field: {tasks_field!r}")


def _load_v3_task_strings(meta_root: Path) -> Dict[int, str]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "pyarrow is required to read LeRobot v3 metadata. "
            "Install deps with: pip install -r requirements.txt"
        ) from exc

    tasks_path = meta_root / "meta" / "tasks.parquet"
    if not tasks_path.is_file():
        return {}
    table = pq.read_table(tasks_path).to_pydict()
    task_col = "task" if "task" in table else "instruction"
    if "task_index" in table:
        return {int(idx): str(text) for idx, text in zip(table["task_index"], table[task_col])}
    return {i: str(text) for i, text in enumerate(table[task_col])}


def _load_language_episodes_from_jsonl(meta_path: Path) -> List[Dict[str, Any]]:
    episodes: List[Dict[str, Any]] = []
    for line in meta_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        idx = int(obj["episode_index"])
        prompt = _prompt_from_tasks_field(obj["tasks"])
        episodes.append(build_language_episode_spec(idx, prompt))
    episodes.sort(key=lambda spec: spec["episode"])
    return episodes


def _load_language_episodes_from_parquet(meta_dir: Path, meta_root: Path) -> List[Dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "pyarrow is required to read LeRobot v3 metadata. "
            "Install deps with: pip install -r requirements.txt"
        ) from exc

    task_strings = _load_v3_task_strings(meta_root)
    parquet_files = sorted(meta_dir.glob("chunk-*/*.parquet"))
    if not parquet_files:
        parquet_files = sorted(meta_dir.glob("**/*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No episode parquet files under {meta_dir}")

    episodes: List[Dict[str, Any]] = []
    for fp in parquet_files:
        table = pq.read_table(fp).to_pydict()
        for i in range(len(table["episode_index"])):
            idx = int(table["episode_index"][i])
            prompt = _prompt_from_tasks_field(table["tasks"][i], task_strings or None)
            episodes.append(build_language_episode_spec(idx, prompt))
    episodes.sort(key=lambda spec: spec["episode"])
    return episodes


def load_language_episodes_from_metadata(dataset_dir: Path) -> List[Dict[str, Any]]:
    """Load per-episode language tasks from LeRobot v2 (jsonl) or v3 (parquet) metadata."""
    searched: List[str] = []
    for root in _metadata_roots(dataset_dir):
        jsonl_path = root / "meta" / "episodes.jsonl"
        if jsonl_path.is_file():
            return _load_language_episodes_from_jsonl(jsonl_path)
        searched.append(str(jsonl_path))

        parquet_dir = root / "meta" / "episodes"
        if parquet_dir.is_dir():
            return _load_language_episodes_from_parquet(parquet_dir, root)
        searched.append(str(parquet_dir))

    raise FileNotFoundError(
        "Could not find episode metadata. Looked for:\n  "
        + "\n  ".join(searched)
        + "\nEnsure the dataset root or its parent contains meta/episodes.jsonl "
        "or meta/episodes/*.parquet."
    )


def discover_episodes(dataset_dir: Path, view: str) -> List[Path]:
    """Find episode videos for the chosen camera view.

    Handles the LeRobot layout ``<view>/chunk-*/episode_*.mp4`` and also a
    flat ``<view>/episode_*.mp4`` fallback.
    """
    view_dir = dataset_dir / view
    if not view_dir.is_dir():
        raise FileNotFoundError(f"View directory not found: {view_dir}")
    episodes = sorted(view_dir.glob("chunk-*/episode_*.mp4"))
    if not episodes:
        episodes = sorted(view_dir.glob("episode_*.mp4"))
    if not episodes:
        raise FileNotFoundError(f"No episode_*.mp4 files under {view_dir}")
    return episodes


def episode_id(video_path: Path) -> str:
    return video_path.stem


def episode_index_from_id(episode_name: str) -> int:
    """Map episode_000003 or 3 to integer episode index."""
    if episode_name.startswith("episode_"):
        return int(episode_name.split("_", 1)[1])
    return int(episode_name)


def resolve_episode_video(dataset_dir: Path, view: str, episode_name: str) -> Path:
    """Return the mp4 path for a named episode under the dataset view."""
    view_dir = dataset_dir / view
    for pattern in (f"chunk-*/{episode_name}.mp4", f"{episode_name}.mp4"):
        matches = sorted(view_dir.glob(pattern))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"No video for {episode_name} under {view_dir}")


def score_language_levels_from_booleans(
    *,
    rubric_type: str,
    reached_for_correct_fruit: bool,
    picked_correct_fruit: bool,
    picked_wrong_fruit: bool,
    reached_for_correct_place: bool,
    placed_on_correct_place: bool,
) -> float:
    """Backward-compatible alias for graders.scoring.score_language_levels."""
    return score_language_levels(
        rubric_type=rubric_type,
        reached_for_correct_fruit=reached_for_correct_fruit,
        picked_correct_fruit=picked_correct_fruit,
        picked_wrong_fruit=picked_wrong_fruit,
        reached_for_correct_place=reached_for_correct_place,
        placed_on_correct_place=placed_on_correct_place,
    )


# --------------------------------------------------------------------------- #
# Grading (delegates to pluggable graders/)
# --------------------------------------------------------------------------- #
def build_grader_config(rubric: Dict[str, Any], args: argparse.Namespace) -> GraderConfig:
    scoring_cfg = rubric.get("scoring") or {}
    calibrated = args.calibrated_thresholds
    if calibrated is None and DEFAULT_CALIBRATION.is_file():
        calibrated = str(DEFAULT_CALIBRATION)

    return GraderConfig(
        eval_server_url=args.eval_server_url,
        fps=args.fps if args.fps is not None else float(rubric.get("fps", 1.0)),
        max_frames=args.max_frames if args.max_frames is not None else rubric.get("max_frames"),
        use_frame_steps=bool(rubric.get("use_frame_steps", False)),
        timeout_s=args.timeout_s,
        success_threshold=float(rubric.get("success_threshold", 0.5)),
        probe_thresholds=rubric.get("probe_thresholds"),
        probe_delay_s=float(rubric.get("probe_delay_s", 0.0)),
        scoring_mode=args.scoring_mode or scoring_cfg.get("mode", "peak"),
        min_consecutive_frames=int(
            scoring_cfg.get("min_consecutive_frames", 2)
        ),
        sustain_ratio=float(scoring_cfg.get("sustain_ratio", 0.8)),
        frame_selection=args.frame_selection or rubric.get("frame_selection", "uniform"),
        extra_views=rubric.get("extra_views"),
        calibrated_thresholds_path=calibrated,
        gemini_model=args.gemini_model,
        gemini_api_key=args.gemini_api_key,
        hybrid_confidence_threshold=args.hybrid_confidence_threshold,
        hybrid_fusion_weight=args.hybrid_fusion_weight,
        grader_tag=args.grader,
    )


def grade_episode_with_grader(
    video_path: Path,
    rubric: Dict[str, Any],
    grader_name: str,
    config: GraderConfig,
) -> Dict[str, Any]:
    grader = get_grader(grader_name)
    result = grader.grade_criteria_episode(video_path, rubric, config)
    return result.to_episode_dict()


def grade_language_episode_with_grader(
    video_path: Path,
    episode_spec: Dict[str, Any],
    rubric: Dict[str, Any],
    grader_name: str,
    config: GraderConfig,
) -> Dict[str, Any]:
    grader = get_grader(grader_name)
    result = grader.grade_language_episode(video_path, episode_spec, rubric, config)
    return result.to_episode_dict()


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
def save_episode_plot(episode_result: Dict[str, Any], out_path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    if "probes" in episode_result:
        criteria = episode_result["probes"]
    else:
        criteria = episode_result["criteria"]
    n = len(criteria)
    fig, axs = plt.subplots(n, 1, figsize=(8, 2.6 * n), squeeze=False)

    for ax, (cid, res) in zip(axs[:, 0], criteria.items()):
        success = res.get("success_probs") or []
        progress = res.get("progress") or []
        if success:
            ax.plot(success, color="purple", linewidth=2, label="success prob")
        if progress:
            ax.plot(progress, color="tab:blue", linewidth=1.5, alpha=0.7, label="progress")
        ax.axhline(res["threshold"], color="gray", linestyle="--", linewidth=1, label="threshold")
        if res.get("peak_frame", -1) >= 0:
            ax.axvline(res["peak_frame"], color="green", linestyle=":", linewidth=1)
        if "points_awarded" in res:
            status = "PASS" if res["points_awarded"] > 0 else "fail"
            title = f"[{cid}] {res['instruction']} -> {status} (+{res['points_awarded']})"
        else:
            status = "PASS" if res["met"] else "fail"
            title = f"[{cid}] {res['instruction']} -> {status}"
        ax.set_title(title, fontsize=9)
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel("score")
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.legend(fontsize=7, loc="upper left")

    axs[-1, 0].set_xlabel("frame")
    fig.suptitle(
        f"{episode_result['episode']} — total {episode_result['total_awarded']}"
        f"/{episode_result['total_possible']}",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def write_episode_json(episode_result: Dict[str, Any], out_dir: Path) -> Path:
    # Keep the JSON compact: drop the long per-frame arrays from the summary.
    slim = json.loads(json.dumps(episode_result))
    for key in ("criteria", "probes"):
        if key in slim:
            for res in slim[key].values():
                res.pop("progress", None)
                res.pop("success_probs", None)
    path = out_dir / f"{episode_result['episode']}_score.json"
    with open(path, "w") as f:
        json.dump(slim, f, indent=2)
    return path


def write_results_csv(
    episode_outcomes: List[Dict[str, Any]],
    rubric: Dict[str, Any],
    out_dir: Path,
) -> Path:
    mode = rubric.get("grading_mode", "criteria")
    path = out_dir / "results.csv"
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        if mode == "language_levels":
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
            for outcome in episode_outcomes:
                if outcome.get("error"):
                    writer.writerow(
                        [
                            outcome["episode"],
                            outcome.get("task", ""),
                            "",
                            "",
                            "error",
                            "",
                            "",
                            "",
                            "",
                            "",
                            "",
                            outcome["error"],
                        ]
                    )
                    continue
                r = outcome["result"]
                writer.writerow(
                    [
                        r["episode"],
                        r["task"],
                        r["target_fruit"],
                        r["rubric_type"],
                        "ok",
                        r["total_awarded"],
                        r["picked_correct_fruit"],
                        r["picked_wrong_fruit"],
                        r["reached_for_correct_fruit"],
                        r["reached_for_correct_place"],
                        r["placed_on_correct_place"],
                        "",
                    ]
                )
            return path

        crit_ids = [c["id"] for c in rubric["criteria"]]
        writer.writerow(["episode", "task", "status", *crit_ids, "total", "possible", "error"])
        for outcome in episode_outcomes:
            row = [outcome["episode"], outcome.get("task", "")]
            if outcome.get("error"):
                row.extend(["error", *[""] * len(crit_ids), "", "", outcome["error"]])
            else:
                r = outcome["result"]
                row.append("ok")
                for cid in crit_ids:
                    row.append(r["criteria"][cid]["points_awarded"])
                row.extend([r["total_awarded"], r["total_possible"], ""])
            writer.writerow(row)
    return path


def print_summary(
    episode_outcomes: List[Dict[str, Any]],
    rubric: Dict[str, Any],
    task: str,
) -> None:
    mode = rubric.get("grading_mode", "criteria")
    if mode == "language_levels":
        header = ["episode", "task", "score", "status"]
        rows: List[List[str]] = []
        for outcome in episode_outcomes:
            if outcome.get("error"):
                rows.append([outcome["episode"], outcome.get("task", ""), "—", "ERROR"])
                continue
            r = outcome["result"]
            rows.append([r["episode"], r["task"], f"{r['total_awarded']:.2f}", "ok"])

        widths = [len(h) for h in header]
        for row in rows:
            for i, cell in enumerate(row):
                widths[i] = max(widths[i], len(str(cell)))

        def fmt_row(cells: List[str]) -> str:
            return "  ".join(str(c).ljust(w) for c, w in zip(cells, widths))

        suite_name = rubric.get("name", "language_following")
        print(f"\n{'=' * 72}")
        print(f"Suite: {suite_name}")
        print(f"{'=' * 72}")
        print(fmt_row(header))
        print("  ".join("-" * w for w in widths))
        for row in rows:
            print(fmt_row(row))
        print("  ".join("-" * w for w in widths))

        ok = [o for o in episode_outcomes if not o.get("error")]
        failed = [o for o in episode_outcomes if o.get("error")]
        grand = sum(o["result"]["total_awarded"] for o in ok)
        print(
            f"\nEpisodes: {len(episode_outcomes)} total  |  "
            f"{len(ok)} graded  |  {len(failed)} failed"
        )
        if ok:
            print(f"Aggregate score: {grand:.2f}/{len(ok):.0f}")
            print(f"Mean score per episode: {grand / len(ok):.3f}")
        return

    crit_ids = [c["id"] for c in rubric["criteria"]]
    header = ["episode", *crit_ids, "total", "status"]
    rows: List[List[str]] = []

    for outcome in episode_outcomes:
        if outcome.get("error"):
            rows.append([outcome["episode"], *["—"] * len(crit_ids), "—", "ERROR"])
            continue
        r = outcome["result"]
        rows.append(
            [
                r["episode"],
                *[f"{r['criteria'][cid]['points_awarded']:.1f}" for cid in crit_ids],
                f"{r['total_awarded']:.1f}/{r['total_possible']:.1f}",
                "ok",
            ]
        )

    widths = [len(h) for h in header]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt_row(cells: List[str]) -> str:
        return "  ".join(str(c).ljust(w) for c, w in zip(cells, widths))

    print(f"\n{'=' * 72}")
    print(f"Task: {task}")
    print(f"{'=' * 72}")
    print(fmt_row(header))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print(fmt_row(row))
    print("  ".join("-" * w for w in widths))

    ok = [o for o in episode_outcomes if not o.get("error")]
    failed = [o for o in episode_outcomes if o.get("error")]
    grand = sum(o["result"]["total_awarded"] for o in ok)
    possible_total = sum(o["result"]["total_possible"] for o in ok)
    print(
        f"\nEpisodes: {len(episode_outcomes)} total  |  "
        f"{len(ok)} graded  |  {len(failed)} failed"
    )
    if ok:
        print(f"Aggregate (graded only): {grand:.1f}/{possible_total:.1f}")
        print(f"Mean score per graded episode: {grand / len(ok):.3f}")


# --------------------------------------------------------------------------- #
# Evaluation vs. human ground truth
# --------------------------------------------------------------------------- #
def resolve_ground_truth_path(rubric: Dict[str, Any], ground_truth_arg: Optional[str]) -> Optional[Path]:
    """Resolve ground-truth CSV from CLI override, rubric key, or suite name."""
    if ground_truth_arg:
        candidate = Path(ground_truth_arg).expanduser()
        if candidate.is_file():
            return candidate
        named = GROUND_TRUTH_DIR / ground_truth_arg
        if named.is_file():
            return named
        if not ground_truth_arg.endswith(".csv"):
            named_csv = GROUND_TRUTH_DIR / f"{ground_truth_arg}.csv"
            if named_csv.is_file():
                return named_csv
        raise FileNotFoundError(f"Ground truth file not found: {ground_truth_arg}")

    for name in (rubric.get("ground_truth"), rubric.get("name")):
        if not name:
            continue
        path = GROUND_TRUTH_DIR / f"{name}.csv"
        if path.is_file():
            return path
    return None


def load_ground_truth(path: Path) -> Dict[int, Dict[str, Any]]:
    """Load human scores keyed by integer episode index."""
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
        raise ValueError(f"No valid rows found in ground truth file: {path}")
    return ground_truth


def load_episode_outcomes_from_csv(out_dir: Path) -> List[Dict[str, Any]]:
    """Rebuild episode outcomes from a prior results.csv (for --eval-only)."""
    csv_path = out_dir / "results.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"No results.csv found in {out_dir}")
    outcomes: List[Dict[str, Any]] = []
    with csv_path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            episode = row.get("episode", "")
            status = row.get("status", "")
            task = row.get("task", "")
            if status == "error":
                outcomes.append({"episode": episode, "task": task, "error": row.get("error", "error")})
                continue
            try:
                score = float(row["score"])
            except (KeyError, ValueError):
                continue
            outcomes.append(
                {
                    "episode": episode,
                    "task": task,
                    "result": {"episode": episode, "task": task, "total_awarded": score},
                }
            )
    if not outcomes:
        raise ValueError(f"No graded rows found in {csv_path}")
    return outcomes


def write_eval_vs_human_csv(
    paired_rows: List[Dict[str, Any]],
    out_dir: Path,
) -> Path:
    path = out_dir / "eval_vs_human.csv"
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "episode",
                "task",
                "human_score",
                "rbm_score",
                "delta",
                "match",
                "human_task",
            ],
        )
        writer.writeheader()
        writer.writerows(paired_rows)
    return path


def print_ground_truth_eval(
    episode_outcomes: List[Dict[str, Any]],
    ground_truth: Dict[int, Dict[str, Any]],
    ground_truth_path: Path,
    out_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Compare Robometer scores to human ground truth and print a summary table."""
    paired: List[tuple[int, float, float, str, str]] = []
    csv_rows: List[Dict[str, Any]] = []

    for outcome in episode_outcomes:
        if outcome.get("error"):
            continue
        ep_idx = episode_index_from_id(outcome["episode"])
        if ep_idx not in ground_truth:
            continue
        human = ground_truth[ep_idx]
        rbm_score = float(outcome["result"]["total_awarded"])
        task = outcome.get("task") or outcome["result"].get("task", "")
        human_score = float(human["score"])
        delta = rbm_score - human_score
        is_match = abs(delta) < 1e-9
        paired.append((ep_idx, human_score, rbm_score, task, human.get("task", "")))
        csv_rows.append(
            {
                "episode": ep_idx,
                "task": task,
                "human_score": human_score,
                "rbm_score": rbm_score,
                "delta": delta,
                "match": is_match,
                "human_task": human.get("task", ""),
            }
        )

    if not paired:
        print("\nNo overlapping episodes between results and ground truth.", file=sys.stderr)
        return None

    print("\n" + "=" * 96)
    print(f"EVAL vs human ground truth ({ground_truth_path})")
    print(f"{'ep':>3}  {'human':>6}  {'rbm':>6}  {'delta':>6}  match  task")
    print("-" * 96)
    exact = 0
    abs_err = 0.0
    for ep_idx, human_score, rbm_score, task, human_task in paired:
        delta = rbm_score - human_score
        is_match = abs(delta) < 1e-9
        exact += int(is_match)
        abs_err += abs(delta)
        flag = "ok" if is_match else ("OVER" if delta > 0 else "under")
        if human_task and human_task != task:
            task = f"{task}  [metadata: {human_task}]"
        print(f"{ep_idx:>3}  {human_score:>6.2f}  {rbm_score:>6.2f}  {delta:>+6.2f}  {flag:<5}  {task}")

    n = len(paired)
    print("-" * 96)
    print(f"exact agreement: {exact}/{n} ({exact / n:.0%})   mean abs error: {abs_err / n:.3f}")
    print(
        f"means -> human: {sum(h for _, h, _, _, _ in paired) / n:.3f}   "
        f"rbm: {sum(r for _, _, r, _, _ in paired) / n:.3f}"
    )
    over = sum(1 for _, h, r, _, _ in paired if r - h > 1e-9)
    under = sum(1 for _, h, r, _, _ in paired if h - r > 1e-9)
    print(f"disagreements -> over-graded: {over}   under-graded: {under}")
    print("=" * 96)

    if out_dir is not None:
        return write_eval_vs_human_csv(csv_rows, out_dir)
    return None


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Grade robot rollout videos against a rubric via a Robometer eval server.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET, help="Root of the LeRobot-style dataset.")
    parser.add_argument("--view", type=str, default=DEFAULT_VIEW, help="Camera view subdir to grade.")
    parser.add_argument("--rubric", type=str, default="rubrics/pick_and_place.yaml", help="Rubric YAML path.")
    parser.add_argument(
        "--suite",
        type=str,
        default=None,
        choices=["pick_and_place", "language_following_easy"],
        help="Shortcut for a built-in rubric (overrides --rubric when set).",
    )
    parser.add_argument("--eval-server-url", type=str, default="http://localhost:8000", help="Robometer eval server URL.")
    parser.add_argument("--episode", type=str, default=None, help="Grade a single episode (e.g. episode_000000).")
    parser.add_argument("--fps", type=float, default=None, help="Frame sampling fps (overrides rubric).")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Cap frames sent to the server (uniform subsample). Prevents GPU OOM on long videos.",
    )
    parser.add_argument("--out", type=str, default="results", help="Output directory for reports/plots.")
    parser.add_argument("--timeout-s", type=float, default=180.0, help="Per-request HTTP timeout in seconds.")
    parser.add_argument("--no-plots", action="store_true", help="Skip per-episode plots.")
    parser.add_argument("--skip-health-check", action="store_true", help="Do not probe the server before grading.")
    parser.add_argument(
        "--ground-truth",
        type=str,
        default=None,
        help="Human scores CSV (path, filename under ground_truth/, or suite name). "
        "Defaults to rubric ground_truth key or ground_truth/<suite>.csv when present.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip grading; load results.csv from --out and compare to ground truth.",
    )
    parser.add_argument(
        "--no-ground-truth",
        action="store_true",
        help="Do not compare results to human ground truth even if a CSV exists.",
    )
    parser.add_argument(
        "--grader",
        type=str,
        default="robometer",
        choices=[
            "robometer_baseline",
            "robometer",
            "gemini_vlm",
            "hybrid_gated",
            "hybrid_arbiter",
            "hybrid_fusion",
        ],
        help="Grading backend to use.",
    )
    parser.add_argument(
        "--scoring-mode",
        type=str,
        default=None,
        choices=["peak", "sustained_peak", "auc"],
        help="Robometer signal scoring mode (overrides rubric scoring.mode).",
    )
    parser.add_argument(
        "--frame-selection",
        type=str,
        default=None,
        choices=["uniform", "keyframes"],
        help="Frame subsampling strategy for Robometer.",
    )
    parser.add_argument(
        "--calibrated-thresholds",
        type=str,
        default=None,
        help="Path to calibrated probe thresholds JSON.",
    )
    parser.add_argument("--gemini-model", type=str, default="gemini-2.0-flash")
    parser.add_argument("--gemini-api-key", type=str, default=None)
    parser.add_argument(
        "--hybrid-confidence-threshold",
        type=float,
        default=0.55,
        help="Robometer confidence gate for hybrid_gated grader.",
    )
    parser.add_argument(
        "--hybrid-fusion-weight",
        type=float,
        default=0.5,
        help="Robometer weight for hybrid_fusion grader.",
    )
    args = parser.parse_args()

    if args.suite == "language_following_easy":
        args.rubric = "rubrics/language_following_easy.yaml"
    elif args.suite == "pick_and_place":
        args.rubric = "rubrics/pick_and_place.yaml"

    rubric = load_rubric(args.rubric)
    grading_mode = rubric.get("grading_mode", "criteria")
    grader_config = build_grader_config(rubric, args)
    fps = grader_config.fps
    max_frames = grader_config.max_frames
    if max_frames is not None:
        max_frames = int(max_frames)
    use_frame_steps = grader_config.use_frame_steps
    success_threshold = grader_config.success_threshold
    probe_thresholds = grader_config.probe_thresholds
    probe_delay_s = grader_config.probe_delay_s
    episode_delay_s = float(rubric.get("episode_delay_s", 0.0))
    episode_retries = int(rubric.get("episode_retries", 0))
    if grading_mode == "language_levels":
        if probe_delay_s == 0.0:
            probe_delay_s = 1.0
            grader_config.probe_delay_s = 1.0
        if episode_delay_s == 0.0:
            episode_delay_s = 4.0
        if episode_retries == 0:
            episode_retries = 2

    needs_robometer = args.grader != "gemini_vlm" or args.grader.startswith("hybrid")

    if rubric.get("dataset") and args.dataset == DEFAULT_DATASET:
        dataset_dir = Path(rubric["dataset"]).expanduser()
    else:
        dataset_dir = Path(args.dataset).expanduser()
    view = rubric.get("view", args.view) if grading_mode == "language_levels" else args.view

    if grading_mode == "language_levels":
        if rubric.get("episodes"):
            episode_specs = rubric["episodes"]
            print("Using episode tasks from rubric YAML (override).", file=sys.stderr)
        else:
            episode_specs = load_language_episodes_from_metadata(dataset_dir)
            print(f"Loaded {len(episode_specs)} episode tasks from dataset metadata.")
        if args.episode:
            episode_specs = [e for e in episode_specs if e["episode"] == args.episode]
            if not episode_specs:
                sys.exit(f"Episode '{args.episode}' not found in metadata/rubric.")
        episodes = [(spec, resolve_episode_video(dataset_dir, view, spec["episode"])) for spec in episode_specs]
    else:
        episodes_paths = discover_episodes(dataset_dir, view)
        if args.episode:
            episodes_paths = [p for p in episodes_paths if p.stem == args.episode]
            if not episodes_paths:
                sys.exit(f"Episode '{args.episode}' not found under {dataset_dir / view}")
        episodes = [(None, p) for p in episodes_paths]

    if not args.skip_health_check and needs_robometer and not rc.health_check(args.eval_server_url):
        print(
            f"WARNING: could not reach eval server at {args.eval_server_url}. "
            "Is it running / tunneled? Proceeding anyway...",
            file=sys.stderr,
        )

    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    ground_truth_path: Optional[Path] = None
    ground_truth: Optional[Dict[int, Dict[str, Any]]] = None
    if not args.no_ground_truth:
        try:
            ground_truth_path = resolve_ground_truth_path(rubric, args.ground_truth)
        except FileNotFoundError as exc:
            sys.exit(str(exc))
        if ground_truth_path is not None:
            ground_truth = load_ground_truth(ground_truth_path)

    if args.eval_only:
        if ground_truth is None:
            sys.exit("--eval-only requires a ground truth CSV (use --ground-truth or add ground_truth to rubric).")
        episode_outcomes = load_episode_outcomes_from_csv(out_dir)
        print_summary(episode_outcomes, rubric, rubric.get("task", rubric.get("name", "")))
        eval_csv = print_ground_truth_eval(episode_outcomes, ground_truth, ground_truth_path, out_dir)
        print(f"\nComparison written to: {eval_csv}")
        return

    task = rubric.get("task", rubric.get("name", ""))
    print(f"Suite: {task}")
    print(f"Dataset: {dataset_dir}  |  view: {view}  |  episodes: {len(episodes)}  |  fps: {fps}")
    if max_frames:
        print(f"Max frames per video: {max_frames}")
    print(f"Grader: {args.grader}")
    print(f"Eval server: {args.eval_server_url}")

    episode_outcomes: List[Dict[str, Any]] = []
    for ep_idx, (episode_spec, video_path) in enumerate(episodes):
        if ep_idx > 0 and episode_delay_s > 0:
            time.sleep(episode_delay_s)
        eid = episode_id(video_path)
        ep_task = episode_spec["task"] if episode_spec else task
        print(f"\n=> Grading {eid} ...")
        if episode_spec:
            print(f"   task: {ep_task}")

        last_err: Optional[Exception] = None
        result = None
        for attempt in range(episode_retries + 1):
            try:
                if grading_mode == "language_levels":
                    result = grade_language_episode_with_grader(
                        video_path=video_path,
                        episode_spec=episode_spec,
                        rubric=rubric,
                        grader_name=args.grader,
                        config=grader_config,
                    )
                else:
                    result = grade_episode_with_grader(
                        video_path=video_path,
                        rubric=rubric,
                        grader_name=args.grader,
                        config=grader_config,
                    )
                last_err = None
                break
            except Exception as e:
                last_err = e
                err_str = str(e)
                is_retryable = "500" in err_str or "Connection" in err_str or "OOM" in err_str
                if is_retryable and attempt < episode_retries:
                    wait = episode_delay_s * (attempt + 1)
                    print(
                        f"   retry {attempt + 1}/{episode_retries} after error "
                        f"(waiting {wait:.0f}s)...",
                        file=sys.stderr,
                    )
                    time.sleep(wait)
                    continue
                break

        if last_err is not None or result is None:
            print(f"   ERROR grading {eid}: {last_err}", file=sys.stderr)
            episode_outcomes.append({"episode": eid, "task": ep_task, "error": str(last_err)})
            continue

        if grading_mode == "language_levels":
            if "probes" in result:
                for probe_id, res in result["probes"].items():
                    status = "PASS" if res["met"] else "fail"
                    print(
                        f"   [{probe_id}] success={res['success_peak']:.3f} "
                        f"progress={res['progress_peak']:.3f} "
                        f"(thr={res['threshold']:.2f}) -> {status}"
                    )
            meta = result.get("grader_metadata") or {}
            if meta.get("decision"):
                print(f"   hybrid decision: {meta['decision']} (confidence={meta.get('robometer_confidence', 'n/a')})")
            print(
                f"   score: {result['total_awarded']:.2f}  "
                f"pick={result.get('picked_correct_fruit')}, wrong={result.get('picked_wrong_fruit')}, "
                f"reach_place={result.get('reached_for_correct_place')}, "
                f"place={result.get('placed_on_correct_place')}"
            )
        else:
            for cid, res in result["criteria"].items():
                status = "PASS" if res["points_awarded"] > 0 else "fail"
                note = f"  ({res['ordering_note']})" if res.get("ordering_note") else ""
                print(
                    f"   [{cid}] peak {res['signal']}={res['peak_score']:.3f} "
                    f"@frame {res['peak_frame']} vs thr {res['threshold']:.2f} -> "
                    f"{status} +{res['points_awarded']}{note}"
                )
            print(f"   total: {result['total_awarded']}/{result['total_possible']}")

        write_episode_json(result, out_dir)
        if not args.no_plots:
            save_episode_plot(result, out_dir / f"{eid}_plot.png")
        episode_outcomes.append({"episode": eid, "task": ep_task, "result": result})

    if not any(not o.get("error") for o in episode_outcomes):
        sys.exit("No episodes were graded successfully.")

    csv_path = write_results_csv(episode_outcomes, rubric, out_dir)
    print_summary(episode_outcomes, rubric, task)
    eval_csv: Optional[Path] = None
    if ground_truth is not None and ground_truth_path is not None:
        eval_csv = print_ground_truth_eval(
            episode_outcomes, ground_truth, ground_truth_path, out_dir
        )
    print(f"\nReports written to: {out_dir}")
    print(f"Aggregate CSV: {csv_path}")
    if eval_csv is not None:
        print(f"Human comparison CSV: {eval_csv}")


if __name__ == "__main__":
    main()
