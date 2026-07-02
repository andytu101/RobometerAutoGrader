"""Thin HTTP client for a running Robometer (RBM) eval server.

No `robometer` dependency required. This wraps the eval server's
``/evaluate_batch_npy`` endpoint: given a video (or frame array) and a task
instruction, it returns per-frame progress (reward) and per-frame success
probabilities.

The payload format mirrors the reference client shipped with the Robometer
repo (``scripts/example_inference.py``).
"""

from __future__ import annotations

import io
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests


def extract_frames(video_path: str, fps: float = 1.0) -> np.ndarray:
    """Extract frames from a video file/URL as a uint8 array ``(T, H, W, C)``.

    Uses ``decord`` and samples frames to approximate the requested ``fps``.
    """
    if video_path is None:
        raise ValueError("video_path is None")

    is_url = video_path.startswith(("http://", "https://"))
    is_local_file = os.path.exists(video_path) if not is_url else False
    if not is_url and not is_local_file:
        raise FileNotFoundError(video_path)

    try:
        import decord  # type: ignore

        vr = decord.VideoReader(video_path, num_threads=1)
        total_frames = len(vr)

        try:
            native_fps = float(vr.get_avg_fps())
        except Exception:
            native_fps = 1.0

        if fps is None or fps <= 0:
            fps = native_fps

        if native_fps > 0:
            desired_frames = int(round(total_frames * (fps / native_fps)))
        else:
            desired_frames = total_frames

        desired_frames = max(1, min(desired_frames, total_frames))

        if desired_frames == total_frames:
            frame_indices = list(range(total_frames))
        else:
            frame_indices = np.linspace(0, total_frames - 1, desired_frames, dtype=int).tolist()

        frames_array = vr.get_batch(frame_indices).asnumpy()  # (T, H, W, C)
        del vr
        return frames_array
    except Exception as e:
        raise RuntimeError(f"Error extracting frames from {video_path}: {e}")


def subsample_frames(frames: np.ndarray, max_frames: int) -> np.ndarray:
    """Uniformly subsample to at most ``max_frames`` (keeps first and last)."""
    if max_frames <= 0 or frames.shape[0] <= max_frames:
        return frames
    indices = np.linspace(0, frames.shape[0] - 1, max_frames, dtype=int)
    return frames[indices]


def select_keyframes(frames: np.ndarray, max_frames: int) -> np.ndarray:
    """Select start, end, and motion-heavy frames for richer coverage.

    Uses frame-to-frame grayscale diff as a proxy for motion (optical flow).
    """
    if max_frames <= 0 or frames.shape[0] <= max_frames:
        return frames

    n = frames.shape[0]
    indices = {0, n - 1}

    if n > 2:
        gray = frames.astype(np.float32).mean(axis=-1)  # (T, H, W)
        diffs = np.abs(np.diff(gray, axis=0)).mean(axis=(1, 2))  # (T-1,)
        motion_indices = np.argsort(diffs)[::-1]
        for idx in motion_indices:
            indices.add(int(idx))
            indices.add(int(idx + 1))
            if len(indices) >= max_frames:
                break

    if len(indices) < max_frames:
        uniform = np.linspace(0, n - 1, max_frames, dtype=int)
        indices.update(int(i) for i in uniform)

    selected = sorted(indices)[:max_frames]
    return frames[selected]


def load_frames_input(
    video_or_array_path: str,
    *,
    fps: float = 1.0,
    max_frames: Optional[int] = None,
    frame_selection: str = "uniform",
) -> np.ndarray:
    """Load frames from a video (path/URL) or a ``.npy``/``.npz`` frame array.

    Returns a uint8 array of shape ``(T, H, W, C)``.
    """
    if video_or_array_path.endswith(".npy"):
        frames_array = np.load(video_or_array_path)
    elif video_or_array_path.endswith(".npz"):
        with np.load(video_or_array_path, allow_pickle=False) as npz:
            if "arr_0" in npz:
                frames_array = npz["arr_0"].copy()
            else:
                frames_array = next(iter(npz.values())).copy()
    else:
        frames_array = extract_frames(video_or_array_path, fps=fps)

    if frames_array is None or frames_array.size == 0:
        raise RuntimeError("Could not extract frames from input.")

    if frames_array.dtype != np.uint8:
        frames_array = np.clip(frames_array, 0, 255).astype(np.uint8)

    # Normalize channel-first arrays to channel-last.
    if frames_array.ndim == 4:
        if frames_array.shape[1] in (1, 3) and frames_array.shape[-1] not in (1, 3):
            frames_array = frames_array.transpose(0, 2, 3, 1)

    if max_frames is not None:
        if frame_selection == "keyframes":
            frames_array = select_keyframes(frames_array, max_frames)
        else:
            frames_array = subsample_frames(frames_array, max_frames)

    return frames_array


def _numpy_to_npy_file_tuple(arr: np.ndarray, filename: str) -> Tuple[str, io.BytesIO, str]:
    buf = io.BytesIO()
    np.save(buf, arr)
    buf.seek(0)
    return (filename, buf, "application/octet-stream")


def build_multipart_payload(samples: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Convert sample dicts into ``files`` and ``data`` mappings for ``requests.post``.

    Numpy arrays in trajectory fields are moved to ``.npy`` blobs and replaced
    with ``{"__numpy_file__": <file_key>}`` references.
    """
    files: Dict[str, Any] = {}
    data: Dict[str, str] = {}

    numpy_fields = ["frames", "lang_vector", "video_embeddings"]

    for i, sample in enumerate(samples):
        sample_copy = json.loads(json.dumps(sample, default=str))
        traj = sample.get("trajectory", {})
        traj_copy = sample_copy.get("trajectory", {})

        for field in numpy_fields:
            val = traj.get(field, None)
            if val is None:
                continue

            if hasattr(val, "detach") and hasattr(val, "cpu"):
                val = val.detach().cpu().numpy()

            if isinstance(val, np.ndarray):
                file_key = f"sample_{i}_trajectory_{field}"
                files[file_key] = _numpy_to_npy_file_tuple(val, f"{file_key}.npy")
                traj_copy[field] = {"__numpy_file__": file_key}
            else:
                traj_copy[field] = val

        if "frames_shape" in traj_copy and isinstance(traj_copy["frames_shape"], (tuple, list)):
            traj_copy["frames_shape"] = [int(x) for x in traj_copy["frames_shape"]]

        sample_copy["trajectory"] = traj_copy
        data[f"sample_{i}"] = json.dumps(sample_copy)

    return files, data


def post_evaluate_batch_npy(
    eval_server_url: str,
    samples: List[Dict[str, Any]],
    timeout_s: float = 120.0,
    use_frame_steps: bool = False,
    max_retries: int = 2,
    retry_wait_s: float = 5.0,
) -> Dict[str, Any]:
    url = eval_server_url.rstrip("/") + "/evaluate_batch_npy"
    last_err: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        files, data = build_multipart_payload(samples)
        data["use_frame_steps"] = "true" if use_frame_steps else "false"
        try:
            resp = requests.post(url, files=files, data=data, timeout=timeout_s)
            resp.raise_for_status()
            return resp.json()
        except requests.HTTPError as e:
            last_err = e
            if e.response is not None and e.response.status_code == 500 and attempt < max_retries:
                time.sleep(retry_wait_s * (attempt + 1))
                continue
            raise
        except requests.RequestException as e:
            last_err = e
            if attempt < max_retries:
                time.sleep(retry_wait_s * (attempt + 1))
                continue
            raise
    raise last_err  # pragma: no cover


def extract_rewards_from_server_output(outputs: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Parse server JSON into per-frame progress and success-probability arrays."""
    outputs_progress = outputs.get("outputs_progress")
    if outputs_progress is None:
        raise ValueError("No `outputs_progress` in server response")
    progress_pred = outputs_progress.get("progress_pred", [])

    if progress_pred and len(progress_pred) > 0:
        progress_array = np.array(progress_pred[0], dtype=np.float32)
    else:
        progress_array = np.array([], dtype=np.float32)

    outputs_success = outputs.get("outputs_success", {})
    success_probs = outputs_success.get("success_probs", []) if outputs_success else []
    if success_probs and len(success_probs) > 0:
        success_array = np.array(success_probs[0], dtype=np.float32)
    else:
        success_array = np.array([], dtype=np.float32)

    return progress_array, success_array


def make_progress_sample(
    frames: np.ndarray,
    task: str,
    sample_id: str,
    subsequence_length: int,
) -> Dict[str, Any]:
    return {
        "sample_type": "progress",
        "trajectory": {
            "frames": frames,
            "frames_shape": tuple(frames.shape),
            "task": task,
            "id": sample_id,
            "metadata": {"subsequence_length": int(subsequence_length)},
            "video_embeddings": None,
        },
    }


def compute_rewards_per_frame(
    eval_server_url: str,
    video_frames: np.ndarray,
    task: str,
    timeout_s: float = 120.0,
    use_frame_steps: bool = False,
    sample_id: str = "0",
) -> Tuple[np.ndarray, np.ndarray]:
    """Send a trajectory to the eval server and get per-frame progress + success.

    Returns ``(progress, success_probs)``. ``success_probs`` is empty if the
    model has no success head.
    """
    T = int(video_frames.shape[0])
    sample = make_progress_sample(
        frames=video_frames,
        task=task,
        sample_id=sample_id,
        subsequence_length=T,
    )
    outputs = post_evaluate_batch_npy(
        eval_server_url, [sample], timeout_s=timeout_s, use_frame_steps=use_frame_steps
    )
    return extract_rewards_from_server_output(outputs)


def health_check(eval_server_url: str, timeout_s: float = 5.0) -> bool:
    """Best-effort reachability check for the eval server."""
    base = eval_server_url.rstrip("/")
    for path in ("/health", "/", "/docs"):
        try:
            resp = requests.get(base + path, timeout=timeout_s)
            if resp.status_code < 500:
                return True
        except requests.RequestException:
            continue
    return False
