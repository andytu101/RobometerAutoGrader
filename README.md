# Robometer Pick-and-Place Autograder

An autograder for robot manipulation rollouts. It scores recorded episode
videos against a declarative YAML rubric by querying a
[Robometer](https://github.com/robometer/robometer) reward model, which
predicts per-frame **progress** and per-frame **success** from a video plus a
task instruction.

The grader itself is a lightweight HTTP **client** with no `robometer`
dependency. The model runs on a GPU box as an **eval server**; the client
sends frames and reads back predictions.

```
LeRobot dataset (episodes x overhead view)
        │
        ▼
  autograder.py  ──HTTP──►  eval_server.py + Robometer-4B  (remote GPU)
        │                         │
        ▼                         ▼
 per-episode score.json     per-frame progress + success
 results.csv + plots
```

## Do I need to SSH?

You need a machine with a **GPU** (~12-16 GB+ VRAM) to run the ~4B-param model.
You do **not** need to SSH for every grading run:

- Start `eval_server.py` on the GPU box **once** (this step is typically done
  over SSH, or on a cloud GPU / hosted endpoint).
- Then run the autograder from your laptop as an HTTP client.
- Easiest secure path: SSH port-forward the server port so the client can hit
  `http://localhost:8000`:

  ```bash
  ssh -L 8000:localhost:8000 user@gpubox
  ```

If you happen to have a local GPU, run the server locally and skip SSH entirely.

## 1. Set up the Robometer eval server (on the GPU box)

```bash
git clone https://github.com/robometer/robometer.git
cd robometer

# Follow the repo's setup (uv-based). Then launch the eval server.
# NOTE: confirm the exact flags against the cloned repo's README — they vary
# slightly between the README and the example scripts.
uv run python robometer/evals/eval_server.py \
  --config-path=robometer/configs \
  --config-name=eval_config_server \
  model_path=robometer/Robometer-4B \
  server_url=0.0.0.0 \
  server_port=8000
```

The model weights (`robometer/Robometer-4B`) are pulled from Hugging Face on
first run. The server exposes `POST /evaluate_batch_npy`, which this client uses.

## 2. Set up the client (on your laptop)

```bash
cd /Users/ops/Desktop/RobometerAutoGrader
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

If you SSH-tunneled the port, point the client at `http://localhost:8000`
(the default). Otherwise use the box's reachable address.

## 3. Grade

```bash
# All episodes in the dataset (overhead view)
python autograder.py \
  --dataset /Users/ops/Downloads/pnp_toy_in_basket \
  --rubric rubrics/pick_and_place.yaml \
  --eval-server-url http://localhost:8000 \
  --out results/

# A single episode
python autograder.py \
  --dataset /Users/ops/Downloads/pnp_toy_in_basket \
  --episode episode_000000 \
  --rubric rubrics/pick_and_place.yaml
```

Useful flags: `--view` (default `observation.images.overhead`), `--fps`
(overrides the rubric), `--no-plots`, `--timeout-s`, `--skip-health-check`.

## How grading works

The task is decomposed into independently-scored criteria, one Robometer query
each. A criterion's points are awarded when the **peak per-frame success
probability** over the trajectory meets its `success_threshold`. If the model
has no success head, the grader falls back to the per-frame progress signal.

For `rubrics/pick_and_place.yaml` (task: *"Pick up the toy and place it into
the basket."*):

| Criterion | Sub-instruction | Points |
| --- | --- | --- |
| `pick_up` | "pick up the toy fully off the table" | +0.5 |
| `place`   | "place the toy fully in the basket"   | +0.5 |

`place` sets `requires_after: pick_up`, so it only counts if its success frame
occurs at/after the `pick_up` success frame (you can't place before picking up).

## Rubric format

```yaml
task: "Pick up the toy and place it into the basket."
fps: 1.0                # frame sampling rate sent to the server
use_frame_steps: false  # server-side frame-step expansion (slower, can help)
criteria:
  - id: pick_up
    instruction: "pick up the toy fully off the table"
    points: 0.5
    success_threshold: 0.5
  - id: place
    instruction: "place the toy fully in the basket"
    points: 0.5
    success_threshold: 0.5
    requires_after: pick_up   # optional temporal ordering guard
```

To grade a **new task**, add another YAML under `rubrics/` and pass it via
`--rubric`. No code changes needed.

## Language Following Easy suite

10 language-following tasks (fruits → pan, basket, or trash). **Task prompts are read from dataset metadata** (`meta/episodes.jsonl` or `meta/episodes/*.parquet` at the dataset root or its parent), because tasks are randomized per rollout. Each episode is scored on a **level rubric** (0.25 / 0.5 / 0.75 / 1.0).

```bash
python autograder.py \
  --suite language_following_easy \
  --grader robometer \
  --eval-server-url http://localhost:8000 \
  --out results/language_following_easy/
```

### Grader backends (`--grader`)

| Grader | Description |
| --- | --- |
| `robometer_baseline` | Original peak scoring, uniform frame sampling |
| `robometer` | Improved: sustained-peak scoring, keyframe selection, calibrated thresholds |
| `gemini_vlm` | Single Gemini call per episode (requires `GEMINI_API_KEY`) |
| `hybrid_gated` | Robometer when confident; Gemini fallback on low confidence |
| `hybrid_arbiter` | Gemini judges with Robometer probe context |
| `hybrid_fusion` | Weighted blend of Robometer + Gemini scores |

```bash
# Gemini-only (set GEMINI_API_KEY first)
python autograder.py --suite language_following_easy --grader gemini_vlm --out results/gemini/

# Gated hybrid
python autograder.py --suite language_following_easy --grader hybrid_gated --out results/hybrid_gated/
```

### Benchmark evaluation

Compare any grader run to human ground truth:

```bash
python benchmark/evaluate.py \
  --results-dir results/language_following_easy/ \
  --grader robometer
```

Run the full ablation matrix:

```bash
python benchmark/run_ablations.py --suite language_following_easy
python benchmark/run_ablations.py --eval-only   # re-evaluate existing runs
```

Calibrate probe thresholds from a Robometer grading run:

```bash
python calibration/calibrate.py --score-dir results/language_following_easy/
```

Dataset defaults (in `rubrics/language_following_easy.yaml`):

```
~/RobometerAutoGrader/downloads/session003_103450_checkpoint-15000/
  meta/episodes/...                    # authoritative task prompts
  episodes/observation.images.top/episode_000000.mp4  ...  episode_000009.mp4
```

Override dataset or view if needed:

```bash
python autograder.py --suite language_following_easy \
  --dataset ~/RobometerAutoGrader/downloads/session003_103450_checkpoint-15000/episodes \
  --view observation.images.top
```

After grading, results are automatically compared to human scores in
`ground_truth/language_following_easy_v2.csv` (exact agreement, mean absolute
error, over/under-graded counts). A side-by-side CSV is written to
`eval_vs_human.csv` in the output directory.

Re-run comparison only (no eval server needed):

```bash
python autograder.py --suite language_following_easy \
  --eval-only --out results/language_following_easy/
```

## Outputs

Written to `--out` (default `results/`):

- `<episode>_score.json` — per-criterion peak score, frame, threshold, and points.
- `<episode>_plot.png` — success/progress curves with threshold and peak markers.
- `results.csv` — one row per episode: per-criterion points, total, possible.

A summary table (all episodes + aggregate) is also printed to the console.

## Input data layout

The grader expects a LeRobot-style dataset:

```
<dataset>/
  observation.images.overhead/chunk-000/episode_000000.mp4  ...  episode_000010.mp4
  observation.images.wrist_l/chunk-000/episode_*.mp4
  observation.images.wrist_r/chunk-000/episode_*.mp4
```

Grading uses the **overhead** view by default (best view of the table, toy, and
basket). Episodes are discovered by globbing
`<view>/chunk-*/episode_*.mp4` (with a flat `<view>/episode_*.mp4` fallback).

## Files

- `autograder.py` — CLI: discovers episodes, delegates to grader backends, writes reports.
- `robometer_client.py` — HTTP wrapper over the eval server's `/evaluate_batch_npy`.
- `gemini_client.py` — Structured Gemini VLM grading client.
- `graders/` — Pluggable grader backends (Robometer, Gemini, hybrid).
- `benchmark/evaluate.py` — Unified human-ground-truth benchmark evaluator.
- `benchmark/run_ablations.py` — Run and compare all grader variants.
- `calibration/calibrate.py` — Grid-search probe thresholds against human labels.
- `rubrics/pick_and_place.yaml` — the pick-and-place rubric.
- `requirements.txt` — client dependencies.
