"""Rebuild the four demonstration plots from the per-clip CSV outputs."""

import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


INK, LABEL, GRID = "#10263D", "#374E63", "#DBE4EC"
PATH, SPEED, CLUTTER = "#006B68", "#1555B5", "#952D62"
INCREASE, DECREASE = "#BC4400", "#095E90"
CALIBRATION = "Distances and speeds use the estimated scale from the demo calibration."


def _read(path, *fields):
    with path.open(encoding="utf-8", newline="") as stream:
        data = np.asarray([[float(row[k]) for k in fields] for row in csv.DictReader(stream)])
    if len(data) < 2 or not np.isfinite(data).all() or np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError(f"{path.name} needs finite samples at increasing times.")
    return data.T


def _style(ax, xlabel, ylabel):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#AABCCC")
    ax.tick_params(axis="both", colors=LABEL, labelsize=10.5, length=0, pad=6)
    ax.set_xlabel(xlabel, color=INK, size=11.5, labelpad=7)
    ax.set_ylabel(ylabel, color=INK, size=11.5, labelpad=11)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=9, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))


def _key(ax, handles):
    ax.legend(handles=handles, frameon=False, ncol=len(handles), fontsize=10.5,
              labelcolor=LABEL, handlelength=1.4, handletextpad=0.35, columnspacing=1.2,
              borderaxespad=0, borderpad=0, loc="center right", bbox_to_anchor=(1, 1.21))


def _path(ax, forward, lateral):
    _style(ax, "Distance along route (m)", "Lateral position (m)")
    ax.axhline(0, color="#8B9FB1", linewidth=1.1, linestyle=(0, (3, 3)))
    ax.plot(forward, lateral, color=PATH, linewidth=2.3)
    edges = [(0, "o", "white", "Start"), (-1, "s", PATH, "End")]
    keys = []
    for i, marker, fill, label in edges:
        style = dict(marker=marker, markersize=8, markerfacecolor=fill,
                     markeredgecolor=PATH, markeredgewidth=2, linestyle="none")
        ax.plot(forward[i], lateral[i], zorder=4, **style)
        keys.append(Line2D([], [], label=label, **style))
    _key(ax, keys)
    ax.margins(x=0.025, y=0.14)
    ax.text(0.5, 1.21, "Axes use different scales", ha="center", va="center",
            fontsize=10.5, color=LABEL, transform=ax.transAxes)


def _series(ax, times, values, duration, events, speed):
    color = SPEED if speed else CLUTTER
    _style(ax, "Time (s)", "Speed (m/s)" if speed else "Clutter (%)")
    ax.set_xlim(0, duration)
    ax.plot(times, values, linewidth=1.9, color=color, zorder=4)
    ax.fill_between(times, values, 0, color=color, alpha=0.07, linewidth=0)
    if speed:
        ax.set_ylim(0, max(0.1, 1.10 * values.max()))
    else:
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.axhline(50, linestyle=(0, (5, 3)), linewidth=1.25, color=LABEL)

    # Align all detected transitions across the two panels. Eligibility for a
    # speed-response calculation is reported separately in events.csv.
    keys = []
    for direction, marker, shade in [("increase", "^", INCREASE), ("decrease", "v", DECREASE)]:
        xs = [float(row["time_s"]) for row in events if row["direction"] == direction]
        if not xs:
            continue
        for x in xs:
            ax.axvline(x, color=shade, alpha=0.8, linewidth=1.15, linestyle=(0, (2, 2)))
        ax.plot(xs, np.full(len(xs), 1.025), clip_on=False, transform=ax.get_xaxis_transform(),
                linestyle="none", marker=marker, markersize=7.5, color=shade)
        keys.append(Line2D([], [], color=shade, marker=marker, linestyle="none",
                           markersize=7.5, label=f"Clutter {direction}"))
    if not speed:
        keys.insert(0, Line2D([], [], color=LABEL, linewidth=1.25, linestyle=(0, (5, 3)),
                              label="High clutter (50%)"))
    if keys:
        _key(ax, keys)


def render_plots(out_dir):
    """Save trajectory.png, walking_speed.png, clutter.png and summary.png."""
    out = Path(out_dir)
    t, x, y = _read(out / "trajectory.csv", "time_s", "forward_m", "lateral_m")
    ts, v = _read(out / "walking_speed.csv", "time_s", "speed_m_s")
    tc, c = _read(out / "sidewalk.csv", "time_s", "clutter_pct")
    with (out / "events.csv").open(encoding="utf-8", newline="") as stream:
        events = list(csv.DictReader(stream))
    # Extend the time axis to the final sample interval without extrapolating
    # any signal. The two time traces retain their own sampling coordinates.
    duration = max(t[-1], ts[-1], tc[-1] + np.median(np.diff(tc)))
    if (v < 0).any() or (c < 0).any() or (c > 100).any():
        raise ValueError("Expected nonnegative walking speeds and clutter in [0, 100].")
    for row in events:
        if row["direction"] not in ("increase", "decrease") or not 0 <= float(row["time_s"]) <= duration:
            raise ValueError("Check event directions and times in events.csv.")

    panels = [
        ("trajectory", "Walking trajectory", PATH, lambda ax: _path(ax, x, y)),
        ("walking_speed", "Walking speed", SPEED, lambda ax: _series(ax, ts, v, duration, events, True)),
        ("clutter", "Environmental clutter", CLUTTER,
         lambda ax: _series(ax, tc, c, duration, events, False)),
    ]
    with mpl.rc_context({"font.family": "DejaVu Sans", "lines.solid_capstyle": "round",
                         "path.simplify": False, "savefig.bbox": None}):
        summary = Figure(figsize=(11.8, 11.5), facecolor="white")
        summary.text(0.036, 0.949, "Walking trajectory, speed and clutter",
                     size=21, weight="bold", color=INK)
        summary.text(0.036, 0.916, CALIBRATION, size=11.5, color=LABEL)
        for i, (name, title, accent, draw) in enumerate(panels):
            single = Figure(figsize=(11.8, 4.1), facecolor="white")
            panel = summary.add_axes([0.108, 0.644 - i * 0.293, 0.853, 0.177])
            separate = single.add_axes([0.108, 0.25, 0.853, 0.561])
            for ax in (panel, separate):
                draw(ax)
                if ax is panel:
                    ax.text(-0.083, 1.21, "ABC"[i], weight="bold", color=accent,
                            fontsize=15, va="center", transform=ax.transAxes)
                ax.text(-0.047 if ax is panel else -0.083, 1.21, title,
                        fontsize=15, weight="bold", color=INK, va="center", transform=ax.transAxes)
            note = CALIBRATION if i < 2 else "Clutter is the percentage of the fixed region outside the sidewalk mask."
            single.text(0.037, 0.050, note, fontsize=10.5, color=LABEL)
            single.savefig(out / f"{name}.png", dpi=160)
        summary.savefig(out / "summary.png", dpi=160)
