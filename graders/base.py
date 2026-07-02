"""Grader protocol and configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol


@dataclass
class GraderConfig:
    """Runtime configuration shared across grader backends."""

    eval_server_url: str = "http://localhost:8000"
    fps: float = 1.0
    max_frames: Optional[int] = None
    use_frame_steps: bool = False
    timeout_s: float = 180.0
    success_threshold: float = 0.5
    probe_thresholds: Optional[Dict[str, float]] = None
    probe_delay_s: float = 1.0
    scoring_mode: str = "peak"  # peak | sustained_peak | auc
    min_consecutive_frames: int = 2
    sustain_ratio: float = 0.8
    frame_selection: str = "uniform"  # uniform | keyframes
    extra_views: Optional[List[str]] = None
    calibrated_thresholds_path: Optional[str] = None
    gemini_model: str = "gemini-2.0-flash"
    gemini_api_key: Optional[str] = None
    hybrid_confidence_threshold: float = 0.55
    hybrid_fusion_weight: float = 0.5
    grader_tag: str = "robometer"


@dataclass
class ScoreResult:
    """Normalized grading output from any backend."""

    episode: str
    video: str
    task: str
    total_awarded: float
    total_possible: float = 1.0
    grader: str = "robometer"
    metadata: Dict[str, Any] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)

    def to_episode_dict(self) -> Dict[str, Any]:
        """Convert to the legacy episode result dict used by reporting."""
        out = dict(self.raw)
        out.setdefault("episode", self.episode)
        out.setdefault("video", self.video)
        out.setdefault("task", self.task)
        out.setdefault("total_awarded", self.total_awarded)
        out.setdefault("total_possible", self.total_possible)
        out["grader"] = self.grader
        if self.metadata:
            out["grader_metadata"] = self.metadata
        return out


class Grader(Protocol):
    name: str

    def grade_criteria_episode(
        self,
        video_path: Path,
        rubric: Dict[str, Any],
        config: GraderConfig,
    ) -> ScoreResult:
        ...

    def grade_language_episode(
        self,
        video_path: Path,
        episode_spec: Dict[str, Any],
        rubric: Dict[str, Any],
        config: GraderConfig,
    ) -> ScoreResult:
        ...


def get_grader(name: str) -> Grader:
    """Instantiate a grader backend by name."""
    key = name.strip().lower()
    if key in ("robometer", "robometer_baseline", "robometer_improved"):
        from graders.robometer import RobometerGrader

        baseline = key == "robometer_baseline"
        improved = key in ("robometer", "robometer_improved")
        return RobometerGrader(baseline=baseline and not improved, improved=improved or key == "robometer")
    if key == "gemini_vlm":
        from graders.gemini_vlm import GeminiVLMGrader

        return GeminiVLMGrader()
    if key == "hybrid_gated":
        from graders.hybrid_gated import HybridGatedGrader

        return HybridGatedGrader(mode="gated")
    if key == "hybrid_arbiter":
        from graders.hybrid_gated import HybridGatedGrader

        return HybridGatedGrader(mode="arbiter")
    if key == "hybrid_fusion":
        from graders.hybrid_gated import HybridGatedGrader

        return HybridGatedGrader(mode="fusion")
    raise ValueError(
        f"Unknown grader {name!r}. Choose from: "
        "robometer_baseline, robometer, gemini_vlm, hybrid_gated, hybrid_arbiter, hybrid_fusion"
    )
