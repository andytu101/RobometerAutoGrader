"""Tests for scoring and benchmark evaluation."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPT_DIR))

from graders.scoring import (  # noqa: E402
    compute_robometer_confidence,
    evaluate_signal,
    score_language_levels,
)
from benchmark.evaluate import compare_to_human, load_ground_truth  # noqa: E402
from robometer_client import select_keyframes, subsample_frames  # noqa: E402


class TestScoring(unittest.TestCase):
    def test_sustained_peak_requires_consecutive(self):
        values = np.array([0.1, 0.2, 0.9, 0.85, 0.82, 0.1])
        peak_only = evaluate_signal(values, 0.5, mode="peak")
        sustained = evaluate_signal(values, 0.5, mode="sustained_peak", min_consecutive=2)
        self.assertTrue(peak_only["met"])
        self.assertTrue(sustained["met"])

        spike = np.array([0.1, 0.95, 0.1, 0.1])
        self.assertTrue(evaluate_signal(spike, 0.5, mode="peak")["met"])
        self.assertFalse(evaluate_signal(spike, 0.5, mode="sustained_peak", min_consecutive=2)["met"])

    def test_language_levels_trash(self):
        score = score_language_levels(
            rubric_type="trash",
            reached_for_correct_fruit=False,
            picked_correct_fruit=True,
            picked_wrong_fruit=False,
            reached_for_correct_place=False,
            placed_on_correct_place=False,
        )
        self.assertEqual(score, 0.5)

    def test_robometer_confidence_low_near_threshold(self):
        probes = {
            "reach_correct_fruit": {"success_peak": 0.031},
            "pick_correct_fruit": {"success_peak": 0.11},
            "pick_any_fruit": {"success_peak": 0.11},
            "reach_correct_place": {"success_peak": 0.11},
            "place_correct": {"success_peak": 0.11},
        }
        thresholds = {k: 0.12 for k in probes}
        thresholds["reach_correct_fruit"] = 0.03
        conf, reasons = compute_robometer_confidence(probes, thresholds, 0.12)
        self.assertLess(conf, 0.6)
        self.assertTrue(any("near_threshold" in r for r in reasons))


class TestFrameSelection(unittest.TestCase):
    def test_keyframes_includes_motion(self):
        frames = np.zeros((20, 32, 32, 3), dtype=np.uint8)
        frames[10] = 255  # motion spike between 9 and 10
        selected = select_keyframes(frames, max_frames=5)
        self.assertEqual(selected.shape[0], 5)
        self.assertTrue(np.array_equal(selected[0], frames[0]))


class TestBenchmarkEvaluate(unittest.TestCase):
    def test_compare_to_human(self):
        gt = {0: {"score": 0.25, "task": "t0"}, 1: {"score": 1.0, "task": "t1"}}
        scores = [
            {"episode": "episode_000000", "episode_index": 0, "task": "t0", "score": 0.25},
            {"episode": "episode_000001", "episode_index": 1, "task": "t1", "score": 0.5},
        ]
        result = compare_to_human(scores, gt, "test_grader")
        self.assertEqual(result["exact"], 1)
        self.assertEqual(result["n"], 2)
        self.assertAlmostEqual(result["mae"], 0.25)


if __name__ == "__main__":
    unittest.main()
