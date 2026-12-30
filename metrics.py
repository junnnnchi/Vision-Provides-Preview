"""Single-clip walking speed, sidewalk clutter and transition responses.

The reference for a transition is estimated within this clip. Truncating a
segment changes smoothing at its edges, the time strata and available controls.
No cross-participant reference or group comparison is computed here.
"""

import csv
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

HZ = 4
N_CONTROLS = 1000
EVENT_COLUMNS = (
    "time_s", "direction", "change_pp", "pre_clutter_pct", "post_clutter_pct",
    "eligible", "pre_speed_m_s", "post_speed_m_s", "delta_m_s",
    "matched_delta_m_s", "corrected_delta_m_s",
)


def _motion(raw, endpoint_m):
    """Calibrate endpoint displacement, smooth, and rotate into route axes."""
    if raw.ndim != 2 or raw.shape[1] != 3 or len(raw) < 9:
        raise ValueError("Expected at least nine three-component DA3 positions.")
    xy = np.asarray(raw[:, :2], dtype=float)
    delta = xy[-1] - xy[0]
    displacement = np.linalg.norm(delta)
    if not np.isfinite(xy).all() or displacement <= 1e-8:
        raise ValueError("Use finite positions and a nonzero start-to-end displacement.")
    scaled = (xy - xy[0]) * (endpoint_m / displacement)
    smooth = savgol_filter(scaled, window_length=9, polyorder=2, axis=0, mode="interp")
    dx, dy = delta / displacement
    forward, lateral = smooth @ [dx, dy], smooth @ [-dy, dx]
    speed = np.linalg.norm(np.diff(smooth, axis=0), axis=1) * HZ
    return forward, lateral, speed


def _sidewalk(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        keys = ("frame_index", "time_s", "clutter_pct")
        if not set(keys).issubset(reader.fieldnames or []):
            raise ValueError("Expected frame_index, time_s and clutter_pct in sidewalk.csv.")
        values = np.asarray([[float(row[k]) for k in keys] for row in reader])
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("At least two finite sidewalk samples are required.")
    frame, times, score = values.T
    if (frame[0] < 0 or times[0] < 0 or np.any(np.diff(frame) <= 0)
            or np.any(np.diff(times) <= 0) or np.any(frame != np.floor(frame))
            or np.any((score < 0) | (score > 100))):
        raise ValueError("Expected increasing frame indices and times, and clutter in [0, 100].")
    return times, score


def _detect(score):
    """Yield increasing then decreasing transitions, in the study draw order."""
    window = 2 * HZ
    if len(score) < 2 * window:
        return
    pairs = np.lib.stride_tricks.sliding_window_view(score, 2 * window)
    before, after = np.median(pairs[:, :window], axis=1), np.median(pairs[:, window:], axis=1)
    change = after - before
    for sign, direction in [(1, "increase"), (-1, "decrease")]:
        found = np.flatnonzero((sign * change >= 20 - 1e-10)
                               & (np.maximum(before, after) > 30))
        # Chain consecutive same-direction candidates up to 2 s apart.
        # Select the strongest absolute change, resolving ties to the earliest.
        for group in np.split(found, np.flatnonzero(np.diff(found) > 2 * HZ) + 1):
            if len(group):
                j = group[np.argmax(np.abs(change[group]))]
                yield int(j + window), direction, float(before[j]), float(after[j])


def _responses(speed, score, seed):
    """Subtract the mean of 1,000 same-time-decile speed changes per event."""
    rng = np.random.default_rng(seed)
    n = len(speed)
    indices = np.arange(5 * HZ, n - 6 * HZ + 1)
    sums = np.r_[0., np.cumsum(speed)]
    baseline = (sums[indices] - sums[indices - 5 * HZ]) / (5 * HZ)
    post = (sums[indices + 6 * HZ] - sums[indices + HZ]) / (5 * HZ)
    change = post - baseline
    strata = np.floor((indices / n) / 0.10).astype(int)
    rows = []
    for index, direction, left, right in _detect(score):
        j = index - 5 * HZ
        eligible = 0 <= j < len(indices)
        row = dict(time_s=index / HZ, direction=direction, change_pp=right - left,
                   pre_clutter_pct=left, post_clutter_pct=right, eligible=eligible)
        if eligible:
            pool = np.flatnonzero(strata == strata[j])
            controls = rng.choice(pool, size=N_CONTROLS, replace=True)
            null_mean = float(change[controls].mean())
            row.update(pre_speed_m_s=float(baseline[j]), post_speed_m_s=float(post[j]),
                       delta_m_s=float(change[j]), matched_delta_m_s=null_mean,
                       corrected_delta_m_s=float(change[j] - null_mean))
        rows.append(row)
    return sorted(rows, key=lambda row: row["time_s"])


def _write(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def run_metrics(out_dir, endpoint_m, duration_s, *, seed=20267123):
    """Write calibrated poses, interval speeds and signed event responses.

    endpoint_m is the straight-line distance between the first and last
    sampled positions of the input clip. duration_s is the clip duration.
    A calibration estimate makes all metric distances and speeds estimates.
    """
    out = Path(out_dir)
    endpoint_m, duration_s = float(endpoint_m), float(duration_s)
    if not np.isfinite([endpoint_m, duration_s]).all() or min(endpoint_m, duration_s) <= 0:
        raise ValueError("Endpoint distance and video duration must be positive and finite.")
    raw = np.load(out / "trajectory.npy", allow_pickle=False)
    forward, lateral, speed = _motion(raw, endpoint_m)
    t = np.arange(len(raw)) / HZ
    if abs(t[-1] - duration_s) > 0.4:
        raise ValueError("Pose count at 4 Hz disagrees with the specified video duration.")
    midpoint = (t[:-1] + t[1:]) / 2
    times, score = _sidewalk(out / "sidewalk.csv")
    if times[-1] > duration_s + 1e-6 or times[0] > midpoint[-1]:
        raise ValueError("Sidewalk timestamps do not match the clip time axis.")
    aligned = np.interp(midpoint, times, score, left=np.nan, right=np.nan)
    events = _responses(speed, aligned, seed)
    _write(out / "trajectory.csv", ["time_s", "forward_m", "lateral_m"],
           zip(t, forward, lateral))
    _write(out / "walking_speed.csv", ["time_s", "speed_m_s", "clutter_pct"],
           ((ts, v, c if np.isfinite(c) else None) for ts, v, c in zip(midpoint, speed, aligned)))
    _write(out / "events.csv", EVENT_COLUMNS,
           ([row.get(field) for field in EVENT_COLUMNS] for row in events))

    # Each frame represents the interval between adjacent time midpoints,
    # bounded by the first and last observed timestamps.
    weights = np.diff(np.r_[times[0], (times[:-1] + times[1:]) / 2, times[-1]])
    return {
        "endpoint_m": endpoint_m, "duration_s": duration_s,
        "pose_count": len(raw), "speed_intervals": len(speed),
        "aligned_intervals": int(np.isfinite(aligned).sum()),
        "mean_speed_m_s": endpoint_m / duration_s,
        "path_length_m": float(speed.sum() / HZ),
        "mean_clutter_pct": float(np.average(score, weights=weights)),
        "high_clutter_pct": float(100 * np.average(score >= 50, weights=weights)),
        "events": len(events), "eligible_events": sum(row["eligible"] for row in events),
        "surrogates_per_eligible_event": N_CONTROLS, "seed": int(seed),
    }
