"""Hybrid graders combining Robometer probes with Gemini."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import robometer_client as rc
from gemini_client import grade_video_with_gemini
from graders.base import GraderConfig, ScoreResult
from graders.robometer import RobometerGrader
from graders.gemini_vlm import GeminiVLMGrader


class HybridGatedGrader:
    """Gated, fusion, and arbiter hybrid grading modes."""

    def __init__(self, mode: str = "gated") -> None:
        self.mode = mode
        self.robometer = RobometerGrader(improved=True)
        self.gemini = GeminiVLMGrader()
        self.name = f"hybrid_{mode}"

    def _robometer_probe_summary(self, probe_results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        summary: Dict[str, Any] = {}
        for probe_id, res in probe_results.items():
            summary[probe_id] = {
                "success_peak": res.get("success_peak"),
                "met": res.get("met"),
                "peak_frame": res.get("peak_frame"),
                "threshold": res.get("threshold"),
            }
        return summary

    def grade_language_episode(
        self,
        video_path: Path,
        episode_spec: Dict[str, Any],
        rubric: Dict[str, Any],
        config: GraderConfig,
    ) -> ScoreResult:
        probe_data = self.robometer.run_language_probes(video_path, episode_spec, config)
        rbm_result = self.robometer.grade_language_episode(
            video_path, episode_spec, rubric, config
        )
        rbm_score = rbm_result.total_awarded
        confidence = probe_data["confidence"]
        gemini_calls = 0
        gemini_result: Dict[str, Any] = {}

        if self.mode == "fusion":
            gemini_score_result = self.gemini.grade_language_episode(
                video_path, episode_spec, rubric, config
            )
            gemini_calls = 1
            gemini_score = gemini_score_result.total_awarded
            w = config.hybrid_fusion_weight
            final_score = w * rbm_score + (1.0 - w) * gemini_score
            # Snap to nearest rubric level.
            levels = [0.0, 0.25, 0.5, 0.75, 1.0] if episode_spec["rubric_type"] != "trash" else [0.0, 0.25, 0.5, 1.0]
            final_score = min(levels, key=lambda v: abs(v - final_score))
            decision = "fusion"
            gemini_result = gemini_score_result.raw.get("gemini_result", {})

        elif self.mode == "arbiter":
            frames = rc.load_frames_input(
                str(video_path),
                fps=config.fps,
                max_frames=config.max_frames or 8,
                frame_selection="keyframes",
            )
            gemini_result = grade_video_with_gemini(
                frames=frames,
                task=episode_spec["task"],
                rubric_type=episode_spec["rubric_type"],
                target_fruit=episode_spec["fruit"],
                api_key=config.gemini_api_key,
                model=config.gemini_model,
                robometer_context=self._robometer_probe_summary(probe_data["probe_results"]),
                max_frames=config.max_frames or 8,
            )
            gemini_calls = 1
            final_score = float(gemini_result["score"])
            decision = "arbiter"

        else:  # gated
            if confidence >= config.hybrid_confidence_threshold:
                final_score = rbm_score
                decision = "robometer_high_confidence"
            else:
                gemini_score_result = self.gemini.grade_language_episode(
                    video_path, episode_spec, rubric, config
                )
                gemini_calls = 1
                final_score = gemini_score_result.total_awarded
                decision = "gemini_low_confidence_fallback"
                gemini_result = gemini_score_result.raw.get("gemini_result", {})

        raw = dict(rbm_result.raw)
        raw["total_awarded"] = final_score
        raw["hybrid_decision"] = decision
        raw["hybrid_mode"] = self.mode
        raw["robometer_score"] = rbm_score
        raw["gemini_score"] = gemini_result.get("score") if gemini_result else None
        raw["gemini_result"] = gemini_result or None

        return ScoreResult(
            episode=rbm_result.episode,
            video=rbm_result.video,
            task=rbm_result.task,
            total_awarded=final_score,
            grader=self.name,
            metadata={
                "decision": decision,
                "robometer_confidence": confidence,
                "gemini_calls": gemini_calls,
                "robometer_score": rbm_score,
            },
            raw=raw,
        )

    def grade_criteria_episode(
        self,
        video_path: Path,
        rubric: Dict[str, Any],
        config: GraderConfig,
    ) -> ScoreResult:
        rbm_result = self.robometer.grade_criteria_episode(video_path, rubric, config)
        if self.mode == "gated" and rbm_result.total_awarded >= rbm_result.total_possible * 0.5:
            return ScoreResult(
                episode=rbm_result.episode,
                video=rbm_result.video,
                task=rbm_result.task,
                total_awarded=rbm_result.total_awarded,
                total_possible=rbm_result.total_possible,
                grader=self.name,
                metadata={"decision": "robometer_only", "gemini_calls": 0},
                raw=rbm_result.raw,
            )
        gemini_result = self.gemini.grade_criteria_episode(video_path, rubric, config)
        raw = dict(rbm_result.raw)
        raw["gemini_result"] = gemini_result.raw.get("gemini_result")
        raw["robometer_total"] = rbm_result.total_awarded
        raw["total_awarded"] = gemini_result.total_awarded
        return ScoreResult(
            episode=rbm_result.episode,
            video=rbm_result.video,
            task=rbm_result.task,
            total_awarded=gemini_result.total_awarded,
            total_possible=rbm_result.total_possible,
            grader=self.name,
            metadata={"decision": "gemini_fallback", "gemini_calls": 1},
            raw=raw,
        )
