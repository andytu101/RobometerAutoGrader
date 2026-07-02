"""Gemini VLM standalone grader."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import robometer_client as rc
from gemini_client import grade_video_with_gemini
from graders.base import GraderConfig, ScoreResult
from graders.scoring import score_language_levels


class GeminiVLMGrader:
    name = "gemini_vlm"

    def grade_criteria_episode(
        self,
        video_path: Path,
        rubric: Dict[str, Any],
        config: GraderConfig,
    ) -> ScoreResult:
        frames = rc.load_frames_input(
            str(video_path),
            fps=config.fps,
            max_frames=config.max_frames or 8,
            frame_selection="keyframes",
        )
        task = rubric.get("task", "")
        result = grade_video_with_gemini(
            frames=frames,
            task=task,
            rubric_type="place",
            target_fruit="object",
            api_key=config.gemini_api_key,
            model=config.gemini_model,
            max_frames=config.max_frames or 8,
        )
        # Map binary success to total points for criteria rubrics.
        score = float(result["score"])
        eid = video_path.stem
        raw = {
            "episode": eid,
            "video": str(video_path),
            "task": task,
            "num_frames": int(frames.shape[0]),
            "gemini_result": result,
            "total_awarded": score,
            "total_possible": 1.0,
        }
        return ScoreResult(
            episode=eid,
            video=str(video_path),
            task=task,
            total_awarded=score,
            grader="gemini_vlm",
            metadata={"gemini_calls": 1},
            raw=raw,
        )

    def grade_language_episode(
        self,
        video_path: Path,
        episode_spec: Dict[str, Any],
        rubric: Dict[str, Any],
        config: GraderConfig,
    ) -> ScoreResult:
        frames = rc.load_frames_input(
            str(video_path),
            fps=config.fps,
            max_frames=config.max_frames or 8,
            frame_selection="keyframes",
        )
        task = episode_spec["task"]
        rubric_type = episode_spec["rubric_type"]
        result = grade_video_with_gemini(
            frames=frames,
            task=task,
            rubric_type=rubric_type,
            target_fruit=episode_spec["fruit"],
            api_key=config.gemini_api_key,
            model=config.gemini_model,
            max_frames=config.max_frames or 8,
        )
        checks = result.get("checks") or {}
        # Reconcile score with checks via level rubric when checks are present.
        if checks:
            derived = score_language_levels(
                rubric_type=rubric_type,
                reached_for_correct_fruit=bool(checks.get("reached_correct_fruit")),
                picked_correct_fruit=bool(checks.get("picked_correct_fruit")),
                picked_wrong_fruit=bool(checks.get("picked_wrong_fruit")),
                reached_for_correct_place=bool(checks.get("reached_correct_place")),
                placed_on_correct_place=bool(checks.get("placed_correctly")),
            )
            score = derived
        else:
            score = float(result["score"])

        eid = video_path.stem
        raw = {
            "episode": eid,
            "video": str(video_path),
            "task": task,
            "target_fruit": episode_spec["fruit"],
            "target_place": episode_spec.get("place_desc", ""),
            "rubric_type": rubric_type,
            "num_frames": int(frames.shape[0]),
            "gemini_result": result,
            "total_awarded": score,
            "total_possible": 1.0,
        }
        return ScoreResult(
            episode=eid,
            video=str(video_path),
            task=task,
            total_awarded=score,
            grader="gemini_vlm",
            metadata={"gemini_calls": 1, "level_rationale": result.get("level_rationale", "")},
            raw=raw,
        )
