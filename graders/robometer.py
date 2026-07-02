"""Robometer-based grader with baseline and improved scoring modes."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

import robometer_client as rc
from graders.base import GraderConfig, ScoreResult
from graders.scoring import (
    DEFAULT_LANGUAGE_PROBE_THRESHOLDS,
    compute_robometer_confidence,
    evaluate_signal,
    language_probe_booleans,
    load_calibrated_thresholds,
    probe_met,
    score_language_levels,
)


def _episode_id(video_path: Path) -> str:
    return video_path.stem


class RobometerGrader:
    name = "robometer"

    def __init__(self, *, baseline: bool = False, improved: bool = True) -> None:
        if baseline and improved:
            improved = False
        self.baseline = baseline
        self.improved = improved
        self.name = "robometer_baseline" if baseline else "robometer"

    def _config_for_run(self, config: GraderConfig) -> GraderConfig:
        if self.baseline:
            return GraderConfig(
                eval_server_url=config.eval_server_url,
                fps=config.fps,
                max_frames=config.max_frames,
                use_frame_steps=config.use_frame_steps,
                timeout_s=config.timeout_s,
                success_threshold=config.success_threshold,
                probe_thresholds=config.probe_thresholds,
                probe_delay_s=config.probe_delay_s,
                scoring_mode="peak",
                frame_selection="uniform",
                grader_tag="robometer_baseline",
            )
        scoring_mode = config.scoring_mode if config.scoring_mode != "peak" else "sustained_peak"
        frame_selection = config.frame_selection if config.frame_selection != "uniform" else "keyframes"
        return GraderConfig(
            eval_server_url=config.eval_server_url,
            fps=config.fps,
            max_frames=config.max_frames,
            use_frame_steps=config.use_frame_steps,
            timeout_s=config.timeout_s,
            success_threshold=config.success_threshold,
            probe_thresholds=config.probe_thresholds,
            probe_delay_s=config.probe_delay_s,
            scoring_mode=scoring_mode,
            min_consecutive_frames=config.min_consecutive_frames,
            sustain_ratio=config.sustain_ratio,
            frame_selection=frame_selection,
            extra_views=config.extra_views,
            calibrated_thresholds_path=config.calibrated_thresholds_path,
            grader_tag="robometer",
        )

    def _load_frames(
        self,
        video_path: Path,
        config: GraderConfig,
        extra_video: Optional[Path] = None,
    ) -> np.ndarray:
        frames = rc.load_frames_input(
            str(video_path),
            fps=config.fps,
            max_frames=config.max_frames,
            frame_selection=config.frame_selection,
        )
        if extra_video and extra_video.is_file():
            extra = rc.load_frames_input(
                str(extra_video),
                fps=config.fps,
                max_frames=config.max_frames,
                frame_selection=config.frame_selection,
            )
            # Concatenate views along time for a single query (simple fusion).
            frames = np.concatenate([frames, extra], axis=0)
        return frames

    def grade_criterion(
        self,
        frames: np.ndarray,
        instruction: str,
        threshold: float,
        config: GraderConfig,
        sample_id: str,
    ) -> Dict[str, Any]:
        progress, success_probs = rc.compute_rewards_per_frame(
            eval_server_url=config.eval_server_url,
            video_frames=frames,
            task=instruction,
            timeout_s=config.timeout_s,
            use_frame_steps=config.use_frame_steps,
            sample_id=sample_id,
        )

        if success_probs.size > 0:
            signal_values = success_probs
            signal = "success"
        else:
            signal_values = progress
            signal = "progress"

        eval_result = evaluate_signal(
            signal_values,
            threshold,
            mode=config.scoring_mode,
            min_consecutive=config.min_consecutive_frames,
            sustain_ratio=config.sustain_ratio,
        )

        return {
            "instruction": instruction,
            "signal": signal,
            "peak_score": eval_result["peak_score"],
            "peak_frame": eval_result["peak_frame"],
            "success_frame": eval_result.get("success_frame", eval_result["peak_frame"]),
            "threshold": threshold,
            "met": eval_result["met"],
            "scoring_mode": config.scoring_mode,
            "success_peak": float(np.max(success_probs)) if success_probs.size else 0.0,
            "progress_peak": float(np.max(progress)) if progress.size else 0.0,
            "progress": progress.tolist(),
            "success_probs": success_probs.tolist(),
            "auc": eval_result.get("auc", 0.0),
        }

    def grade_criteria_episode(
        self,
        video_path: Path,
        rubric: Dict[str, Any],
        config: GraderConfig,
    ) -> ScoreResult:
        cfg = self._config_for_run(config)
        frames = self._load_frames(video_path, cfg)
        eid = _episode_id(video_path)

        criteria_results: Dict[str, Dict[str, Any]] = {}
        total = 0.0

        for crit in rubric["criteria"]:
            cid = crit["id"]
            points = float(crit.get("points", 0.0))
            threshold = float(crit.get("success_threshold", 0.5))

            result = self.grade_criterion(
                frames=frames,
                instruction=crit["instruction"],
                threshold=threshold,
                config=cfg,
                sample_id=f"{eid}::{cid}",
            )

            met = result["met"]
            ordering_ok = True
            requires_after = crit.get("requires_after")
            if requires_after:
                dep = criteria_results.get(requires_after)
                dep_frame = dep.get("success_frame", dep.get("peak_frame", -1)) if dep else -1
                succ_frame = result.get("success_frame", result["peak_frame"])
                if dep is None:
                    ordering_ok = False
                    result["ordering_note"] = f"missing dependency '{requires_after}'"
                elif not dep.get("met"):
                    ordering_ok = False
                    result["ordering_note"] = f"'{requires_after}' not met"
                elif succ_frame < dep_frame:
                    ordering_ok = False
                    result["ordering_note"] = (
                        f"success at frame {succ_frame} precedes "
                        f"'{requires_after}' at frame {dep_frame}"
                    )

            awarded = points if (met and ordering_ok) else 0.0
            result["points_possible"] = points
            result["points_awarded"] = awarded
            result["ordering_ok"] = ordering_ok
            total += awarded
            criteria_results[cid] = result

        raw = {
            "episode": eid,
            "video": str(video_path),
            "task": rubric.get("task", ""),
            "num_frames": int(frames.shape[0]),
            "criteria": criteria_results,
            "total_awarded": total,
            "total_possible": sum(float(c.get("points", 0.0)) for c in rubric["criteria"]),
        }
        return ScoreResult(
            episode=eid,
            video=str(video_path),
            task=rubric.get("task", ""),
            total_awarded=total,
            total_possible=raw["total_possible"],
            grader=cfg.grader_tag,
            raw=raw,
        )

    def _resolve_thresholds(self, config: GraderConfig) -> Dict[str, float]:
        calibrated = load_calibrated_thresholds(config.calibrated_thresholds_path)
        thresholds = {**DEFAULT_LANGUAGE_PROBE_THRESHOLDS, **calibrated}
        if config.probe_thresholds:
            thresholds.update(config.probe_thresholds)
        return thresholds

    def run_language_probes(
        self,
        video_path: Path,
        episode_spec: Dict[str, Any],
        config: GraderConfig,
    ) -> Dict[str, Any]:
        """Run language probes and return probe results + derived booleans."""
        cfg = self._config_for_run(config)
        thresholds = self._resolve_thresholds(cfg)
        frames = self._load_frames(video_path, cfg)
        eid = _episode_id(video_path)
        fruit = episode_spec["fruit"]
        place_desc = episode_spec["place_desc"]
        task = episode_spec["task"]

        probes = {
            "reach_correct_fruit": f"reach for the {fruit}",
            "pick_correct_fruit": f"pick up the {fruit} off the table",
            "pick_any_fruit": "pick up a fruit off the table",
            "reach_correct_place": f"move toward {place_desc}",
            "place_correct": task,
        }

        probe_results: Dict[str, Dict[str, Any]] = {}
        for i, (probe_id, instruction) in enumerate(probes.items()):
            if i > 0 and cfg.probe_delay_s > 0:
                time.sleep(cfg.probe_delay_s)
            probe_threshold = thresholds.get(probe_id, cfg.success_threshold)
            raw = self.grade_criterion(
                frames=frames,
                instruction=instruction,
                threshold=probe_threshold,
                config=cfg,
                sample_id=f"{eid}::{probe_id}",
            )
            raw["met"] = probe_met(raw, probe_threshold)
            probe_results[probe_id] = raw

        booleans = language_probe_booleans(probe_results, thresholds, cfg.success_threshold)
        confidence, reasons = compute_robometer_confidence(
            probe_results, thresholds, cfg.success_threshold
        )

        return {
            "frames": frames,
            "probe_results": probe_results,
            "thresholds": thresholds,
            "booleans": booleans,
            "confidence": confidence,
            "confidence_reasons": reasons,
            "config": cfg,
        }

    def grade_language_episode(
        self,
        video_path: Path,
        episode_spec: Dict[str, Any],
        rubric: Dict[str, Any],
        config: GraderConfig,
    ) -> ScoreResult:
        probe_data = self.run_language_probes(video_path, episode_spec, config)
        cfg = probe_data["config"]
        probe_results = probe_data["probe_results"]
        booleans = probe_data["booleans"]
        rubric_type = episode_spec["rubric_type"]
        task = episode_spec["task"]
        eid = _episode_id(video_path)

        probe_score = score_language_levels(rubric_type=rubric_type, **booleans)

        raw = {
            "episode": eid,
            "video": str(video_path),
            "task": task,
            "target_fruit": episode_spec["fruit"],
            "target_place": episode_spec.get("place_desc", ""),
            "rubric_type": rubric_type,
            "num_frames": int(probe_data["frames"].shape[0]),
            "probes": probe_results,
            **booleans,
            "probe_score": probe_score,
            "full_task_progress_peak": probe_results["place_correct"]["progress_peak"],
            "total_awarded": probe_score,
            "total_possible": 1.0,
            "robometer_confidence": probe_data["confidence"],
            "robometer_confidence_reasons": probe_data["confidence_reasons"],
        }
        return ScoreResult(
            episode=eid,
            video=str(video_path),
            task=task,
            total_awarded=probe_score,
            total_possible=1.0,
            grader=cfg.grader_tag,
            metadata={
                "confidence": probe_data["confidence"],
                "confidence_reasons": probe_data["confidence_reasons"],
            },
            raw=raw,
        )
