# Gemini vs Human — Error Research Log

This file documents expected failure modes when running the Gemini VLM grader
against the language-following-easy benchmark. Update after each ablation run.

## Expected failure modes

| Category | Description | Typical symptom |
|---|---|---|
| `fruit_id_error` | Gemini misidentifies fruit color/shape from top camera | human=1.0, pred=0.25 |
| `reach_vs_pick_confusion` | Partial reach scored as full pick | human=0.25, pred=0.5+ |
| `partial_place` | Object near target but not placed scored as 1.0 | human=0.75, pred=1.0 |
| `threshold_spike` | Robometer single-frame spike passes probe | human=0.25, pred=0.5+ |
| `gemini_hallucination` | Gemini asserts success not visible in frames | human=0.0, pred=0.5+ |

## How to populate

After grading with Gemini or hybrid graders:

```bash
python benchmark/run_ablations.py --eval-only --skip-gemini
# or full run when GEMINI_API_KEY and Robometer server are available:
python benchmark/run_ablations.py --suite language_following_easy
```

Results are written to `results/ablations/errors/ablation_errors.md`.

## Notes

- Gemini-only grading uses one API call per episode with 8 keyframes.
- Hybrid arbiter passes Robometer probe peaks as context to reduce hallucination.
- Compare against `ground_truth/language_following_easy_v2.csv` (10 episodes).
