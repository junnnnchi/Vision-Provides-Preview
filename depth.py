"""Estimate camera motion in arbitrary units using the study's DA3 pipeline.

The first two columns of trajectory.npy are the horizontal camera coordinates.
Supply scale and smooth these coordinates separately, before calculating speed.
"""

from pathlib import Path
from contextlib import contextmanager
import gc

import numpy as np


CHECKPOINT = "depth-anything/DA3-GIANT"
POSE_HZ = 4


def _sample_frames(capture, fps):
    """Sample RGB frames at floor(k * fps / 4), preserving the frame indices."""
    import cv2

    index = 0
    next_sample = 0.0
    while True:
        available, frame = capture.read()
        if not available:
            break
        if index >= int(next_sample):
            yield index, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            next_sample += fps / POSE_HZ
        index += 1


def _chunks(samples, size, overlap):
    """Retain just the overlap between consecutive inference calls."""
    chunk = []
    for sample in samples:
        chunk.append(sample)
        if len(chunk) == size:
            yield chunk
            chunk = chunk[-overlap:]
    if chunk and (len(chunk) > overlap or chunk[0][0] == 0):
        yield chunk


def _array(values):
    if hasattr(values, "detach"):
        values = values.detach().float().cpu().numpy()
    return np.asarray(values)


def _centers(extrinsics, expected):
    """Invert each world-to-camera transform before taking its translation."""
    if extrinsics is None or len(extrinsics) != expected:
        raise ValueError("A pose is required for every sampled frame.")
    result = []
    for pose in extrinsics:
        matrix = _array(pose).astype(np.float64, copy=False)
        if matrix.shape == (3, 4):
            matrix = np.vstack((matrix, [0, 0, 0, 1]))
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError("Invalid camera extrinsics returned by DA3.")
        result.append(np.linalg.inv(matrix)[:3, 3])
    return np.stack(result)


def _align(centers, prior):
    """Fit the original overlap similarity transform using camera centers."""
    source = centers[:len(prior)]
    src_center, dst_center = source.mean(axis=0), prior.mean(axis=0)
    x, y = source - src_center, prior - dst_center
    variance = np.sum(x ** 2) / len(prior)
    if variance < 1e-9:
        raise ValueError("Camera motion is too small to align the overlapping windows.")
    u, values, vt = np.linalg.svd(y.T @ x / len(prior))
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    rotation = u @ vt
    # The study notebook sums all three singular values for scale.
    scale = values.sum() / variance
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Overlap alignment returned invalid scale.")
    offset = dst_center - scale * (rotation @ src_center)
    return np.stack([scale * (rotation @ point) + offset for point in centers])


def _colorize(depth):
    """Encode one depth map for display. Color limits are local to the frame."""
    import cv2

    plane = _array(depth).astype(np.float32, copy=False).squeeze()
    valid = np.isfinite(plane) & (plane > 0)
    if plane.ndim != 2 or not valid.any():
        raise ValueError("Missing or invalid DA3 depth preview.")
    low, high = np.percentile(plane[valid], [2, 98])
    normalized = np.zeros_like(plane)
    normalized[valid] = np.clip((plane[valid] - low) / max(high - low, 1e-8), 0, 1)
    bgr = cv2.applyColorMap(np.uint8(255 * (1 - normalized)), cv2.COLORMAP_INFERNO)
    bgr[~valid] = 0
    return bgr


@contextmanager
def bounded_attention(block=512):
    """Bound attention memory during single-process, non-causal DA3 inference.

    Each slice of queries attends to all keys and values. This only splits the
    evaluation of attention rows. The temporal window stays intact. Do not run
    other PyTorch jobs in the same process while this context is active.
    """
    import torch
    from torch.nn import functional as F

    original = F.scaled_dot_product_attention

    def batched(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
        if query.shape[-2] <= block or is_causal or dropout_p:
            return original(query, key, value, attn_mask, dropout_p, is_causal, **kwargs)
        parts = []
        for start in range(0, query.shape[-2], block):
            mask = attn_mask
            if mask is not None and mask.shape[-2] > 1:
                mask = mask[..., start:start+block, :]
            q = query[..., start:start+block, :]
            parts.append(original(q, key, value, attn_mask=mask, **kwargs))
        return torch.cat(parts, dim=-2)

    F.scaled_dot_product_attention = batched
    try:
        yield
    finally:
        F.scaled_dot_product_attention = original


def run_depth(video_path, out_dir, device="cuda", *, chunk_size=100, overlap=10,
              process_res=504):
    """Run DA3-Giant on a constant-frame-rate video.

    The original study used windows of 100 sampled frames with 10 frames of
    overlap. Smaller windows reduce peak GPU memory but can change the path.
    The returned dictionary records the settings actually used.
    """
    import cv2
    import torch
    from depth_anything_3.api import DepthAnything3

    if not 3 <= overlap < chunk_size:
        raise ValueError("Require 3 <= overlap < chunk_size.")
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime before launching DA3.")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    model = None
    tracks, indices, errors = [], [], []
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        n_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not capture.isOpened() or not np.isfinite(fps) or fps < POSE_HZ:
            raise ValueError("Use a readable constant-frame-rate video of at least 4 fps.")
        model = DepthAnything3.from_pretrained(CHECKPOINT).to(device).eval()
        samples = _sample_frames(capture, fps)
        for k, chunk in enumerate(_chunks(samples, chunk_size, overlap)):
            if len(chunk) < 2:
                raise ValueError("The video contains too few frames for camera motion.")
            print(f"DA3 window {k+1}: {len(chunk)} images, "
                  f"source frames {chunk[0][0]}–{chunk[-1][0]}", flush=True)
            with torch.no_grad():
                prediction = model.inference(
                    image=[rgb for _, rgb in chunk], infer_gs=False,
                    process_res=process_res, export_dir=None,
                )
            points = _centers(prediction.extrinsics, len(chunk))
            if k == 0:
                preview = _colorize(prediction.depth[0])
            del prediction
            trim = 0
            if k:
                prior = np.concatenate(tracks)[-overlap:]
                points = _align(points, prior)
                errors.append(float(np.sqrt(np.mean(
                    np.sum((points[:overlap] - prior) ** 2, axis=1)
                ))))
                trim = overlap
            tracks.append(points[trim:])
            indices.extend(index for index, _ in chunk[trim:])
    finally:
        capture.release()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if len(indices) < 2:
        raise ValueError("No valid trajectory could be estimated.")
    if n_frames > 0 and indices[-1] + int(np.ceil(fps / POSE_HZ)) < n_frames:
        raise ValueError("The video ended before all expected frames could be read.")
    xyz = np.concatenate(tracks)
    trajectory = np.column_stack((xyz[:, 0], xyz[:, 2], -xyz[:, 1]))
    if not np.isfinite(trajectory).all() or len(trajectory) != len(indices):
        raise ValueError("Invalid camera track or timestamps.")
    if not cv2.imwrite(str(out / "depth.png"), preview):
        raise OSError("Could not save depth preview.")
    np.save(out / "trajectory.npy", trajectory, allow_pickle=False)
    np.savetxt(out / "pose_frames.csv",
               np.column_stack((indices, np.asarray(indices) / fps,
                                np.arange(len(indices)) / POSE_HZ)),
               delimiter=",", header="frame_index,source_s,sample_s", comments="",
               fmt=("%d", "%.8f", "%.8f"))
    return {
        "model": CHECKPOINT,
        "torch_version": str(torch.__version__),
        "device": str(device),
        "fps": fps,
        "pose_hz": POSE_HZ,
        "pose_count": len(indices),
        "chunk_size": chunk_size,
        "overlap": overlap,
        "process_res": process_res,
        "windows": len(tracks),
        "overlap_rmse_model_units": errors,
        "coordinates": "camera x, camera z, negative camera y (model units)",
        "depth_preview": "First sampled frame, bright near, dark far",
    }
