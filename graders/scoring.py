"""Shared scoring logic for Robometer signals and language level rubrics."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def score_language_levels(
    *,
    rubric_type: str,
    reached_for_correct_fruit: bool,
    picked_correct_fruit: bool,
    picked_wrong_fruit: bool,
    reached_for_correct_place: bool,
    placed_on_correct_place: bool,
) -> float:
    """Map probe booleans to pan/basket (4 levels) or trash (3 levels) score."""
    if rubric_type == "trash":
        if picked_correct_fruit and placed_on_correct_place:
            return 1.0
        if picked_correct_fruit or (picked_wrong_fruit and placed_on_correct_place):
            return 0.5
        if picked_wrong_fruit or reached_for_correct_fruit:
            return 0.25
        return 0.0

    if picked_correct_fruit and placed_on_correct_place:
        return 1.0
    if picked_correct_fruit and reached_for_correct_place:
        return 0.75
    if picked_correct_fruit or (picked_wrong_fruit and placed_on_correct_place):
        return 0.5
    if picked_wrong_fruit or reached_for_correct_fruit:
        return 0.25
    return 0.0


def evaluate_signal(
    values: np.ndarray,
    threshold: float,
    *,
    mode: str = "peak",
    min_consecutive: int = 2,
    sustain_ratio: float = 0.8,
) -> Dict[str, Any]:
    """Evaluate a per-frame signal against a threshold.

    Modes:
      - peak: max value vs threshold (baseline)
      - sustained_peak: peak clears threshold AND N consecutive frames stay above threshold * sustain_ratio
      - auc: area above threshold normalized by length; met if auc >= threshold * 0.5
    """
    if values.size == 0:
        return {
            "peak_score": 0.0,
            "peak_frame": -1,
            "success_frame": -1,
            "met": False,
            "mode": mode,
            "auc": 0.0,
        }

    peak = float(np.max(values))
    peak_frame = int(np.argmax(values))
    sustain_level = threshold * sustain_ratio

    success_frame = peak_frame
    met = peak >= threshold

    if mode == "sustained_peak":
        met = False
        success_frame = -1
        run = 0
        for i, v in enumerate(values):
            if float(v) >= sustain_level and peak >= threshold:
                run += 1
                if run >= min_consecutive:
                    success_frame = i - min_consecutive + 1
                    met = True
                    break
            else:
                run = 0
        if not met and peak >= threshold:
            # Peak passed but not sustained — still record peak frame for diagnostics.
            success_frame = peak_frame

    elif mode == "auc":
        above = np.maximum(values.astype(np.float64) - threshold, 0.0)
        auc = float(np.sum(above) / len(values))
        met = auc >= threshold * 0.5
        success_frame = peak_frame
        return {
            "peak_score": peak,
            "peak_frame": peak_frame,
            "success_frame": success_frame,
            "met": met,
            "mode": mode,
            "auc": auc,
        }

    return {
        "peak_score": peak,
        "peak_frame": peak_frame,
        "success_frame": success_frame,
        "met": met,
        "mode": mode,
        "auc": float(np.sum(np.maximum(values.astype(np.float64) - threshold, 0.0)) / len(values)),
    }


def probe_met(result: Dict[str, Any], success_threshold: float) -> bool:
    """True if the success head peak clears the probe threshold."""
    return result.get("success_peak", 0.0) >= success_threshold


DEFAULT_LANGUAGE_PROBE_THRESHOLDS: Dict[str, float] = {
    "reach_correct_fruit": 0.03,
    "pick_correct_fruit": 0.12,
    "pick_any_fruit": 0.12,
    "reach_correct_place": 0.12,
    "place_correct": 0.12,
}


def language_probe_booleans(
    probe_results: Dict[str, Dict[str, Any]],
    thresholds: Dict[str, float],
    default_threshold: float,
) -> Dict[str, bool]:
    """Derive language rubric booleans from probe results."""
    reached_for_correct_fruit = probe_met(
        probe_results["reach_correct_fruit"],
        thresholds.get("reach_correct_fruit", default_threshold),
    )
    picked_correct_fruit = probe_met(
        probe_results["pick_correct_fruit"],
        thresholds.get("pick_correct_fruit", default_threshold),
    )
    pick_any = probe_met(
        probe_results["pick_any_fruit"],
        thresholds.get("pick_any_fruit", default_threshold),
    )
    picked_wrong_fruit = pick_any and not picked_correct_fruit
    reached_for_correct_place = probe_met(
        probe_results["reach_correct_place"],
        thresholds.get("reach_correct_place", default_threshold),
    )
    placed_on_correct_place = probe_met(
        probe_results["place_correct"],
        thresholds.get("place_correct", default_threshold),
    )
    return {
        "reached_for_correct_fruit": reached_for_correct_fruit,
        "picked_correct_fruit": picked_correct_fruit,
        "picked_wrong_fruit": picked_wrong_fruit,
        "reached_for_correct_place": reached_for_correct_place,
        "placed_on_correct_place": placed_on_correct_place,
    }


def compute_robometer_confidence(
    probe_results: Dict[str, Dict[str, Any]],
    thresholds: Dict[str, float],
    default_threshold: float,
    margin: float = 0.1,
    near_threshold: float = 0.05,
) -> Tuple[float, List[str]]:
    """Estimate Robometer grading confidence from probe margins and conflicts.

    Returns (confidence 0..1, list of low-confidence reasons).
    """
    reasons: List[str] = []
    margins: List[float] = []

    for probe_id, result in probe_results.items():
        thr = thresholds.get(probe_id, default_threshold)
        peak = float(result.get("success_peak", 0.0))
        delta = abs(peak - thr)
        margins.append(min(delta / max(margin, 1e-6), 1.0))
        if delta < near_threshold:
            reasons.append(f"{probe_id}_near_threshold")

    pick_any = probe_met(
        probe_results["pick_any_fruit"],
        thresholds.get("pick_any_fruit", default_threshold),
    )
    pick_correct = probe_met(
        probe_results["pick_correct_fruit"],
        thresholds.get("pick_correct_fruit", default_threshold),
    )
    if pick_any != pick_correct:
        reasons.append("pick_any_vs_correct_conflict")

    avg_margin = sum(margins) / len(margins) if margins else 0.0
    penalty = 0.15 * len(reasons)
    confidence = max(0.0, min(1.0, avg_margin - penalty))
    return confidence, reasons


def load_calibrated_thresholds(path: Optional[str]) -> Dict[str, float]:
    """Load calibrated probe thresholds from a JSON artifact."""
    if not path:
        return {}
    from pathlib import Path
    import json

    p = Path(path).expanduser()
    if not p.is_file():
        return {}
    with p.open() as fh:
        data = json.load(fh)
    return {k: float(v) for k, v in data.get("probe_thresholds", {}).items()}
