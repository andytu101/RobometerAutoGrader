"""Gemini API client for structured video grading."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PROMPT_PATH = SCRIPT_DIR / "prompts" / "language_following_easy.txt"

LANGUAGE_LEVEL_RUBRIC = """
Score levels for pan/basket tasks:
  1.0 — correct fruit picked AND placed on correct target
  0.75 — correct fruit picked AND reached correct place (not placed)
  0.5 — correct fruit picked OR wrong fruit placed correctly
  0.25 — wrong fruit picked OR reached for correct fruit only
  0.0 — none of the above

Score levels for trash tasks:
  1.0 — correct fruit picked AND placed in trash
  0.5 — correct fruit picked OR wrong fruit in trash
  0.25 — wrong fruit picked OR reached for correct fruit only
  0.0 — none of the above
"""


def _load_prompt_template(path: Optional[Path] = None) -> str:
    prompt_path = path or DEFAULT_PROMPT_PATH
    if prompt_path.is_file():
        return prompt_path.read_text()
    return (
        "You are grading a robot manipulation video.\n"
        "Task: {task}\n"
        "Rubric type: {rubric_type}\n"
        "{level_rubric}\n"
        "Return JSON with keys: score, level_rationale, checks, evidence_frames.\n"
        "checks must include: reached_correct_fruit, picked_correct_fruit, "
        "picked_wrong_fruit, reached_correct_place, placed_correctly (booleans).\n"
        "score must be one of the discrete levels above."
    )


def _encode_frames_as_jpeg_parts(frames: np.ndarray, max_frames: int = 8) -> List[Any]:
    """Convert uint8 frames to inline image parts for Gemini."""
    from PIL import Image
    import io

    if frames.shape[0] > max_frames:
        indices = np.linspace(0, frames.shape[0] - 1, max_frames, dtype=int)
        frames = frames[indices]

    parts: List[Any] = []
    for i, frame in enumerate(frames):
        img = Image.fromarray(frame.astype(np.uint8))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": buf.getvalue()}})
        parts.append({"text": f"Frame {i} (sampled from episode)."})
    return parts


def _parse_json_response(text: str) -> Dict[str, Any]:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()
    return json.loads(text)


def _normalize_score(value: Any, rubric_type: str) -> float:
    score = float(value)
    valid = {0.0, 0.25, 0.5, 0.75, 1.0} if rubric_type != "trash" else {0.0, 0.25, 0.5, 1.0}
    if score in valid:
        return score
    # Snap to nearest valid level.
    return min(valid, key=lambda v: abs(v - score))


def grade_video_with_gemini(
    *,
    frames: np.ndarray,
    task: str,
    rubric_type: str,
    target_fruit: str,
    api_key: Optional[str] = None,
    model: str = "gemini-2.0-flash",
    prompt_path: Optional[Path] = None,
    robometer_context: Optional[Dict[str, Any]] = None,
    max_frames: int = 8,
    max_retries: int = 2,
) -> Dict[str, Any]:
    """Grade an episode video with Gemini and return structured output."""
    api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Gemini API key required. Set GEMINI_API_KEY or GOOGLE_API_KEY environment variable."
        )

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise ImportError(
            "google-genai is required. Install with: pip install google-genai"
        ) from exc

    client = genai.Client(api_key=api_key)
    template = _load_prompt_template(prompt_path)
    prompt_text = template.format(
        task=task,
        rubric_type=rubric_type,
        target_fruit=target_fruit,
        level_rubric=LANGUAGE_LEVEL_RUBRIC,
    )

    if robometer_context:
        prompt_text += (
            "\n\nRobometer probe summary (trust unless visual evidence contradicts):\n"
            + json.dumps(robometer_context, indent=2)
        )

    parts: List[Any] = [{"text": prompt_text}]
    parts.extend(_encode_frames_as_jpeg_parts(frames, max_frames=max_frames))

    last_err: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=types.Content(role="user", parts=parts),
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            text = response.text or ""
            parsed = _parse_json_response(text)
            score = _normalize_score(parsed.get("score", 0.0), rubric_type)
            checks = parsed.get("checks") or {}
            return {
                "score": score,
                "level_rationale": parsed.get("level_rationale", ""),
                "checks": checks,
                "evidence_frames": parsed.get("evidence_frames", []),
                "raw_response": text,
                "model": model,
            }
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                continue
            raise RuntimeError(f"Gemini grading failed after {max_retries + 1} attempts: {last_err}") from exc

    raise RuntimeError(f"Gemini grading failed: {last_err}")
