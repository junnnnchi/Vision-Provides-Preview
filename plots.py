"""Rebuild the four demonstration plots from the per-clip CSV outputs."""

import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator


INK, SECONDARY = "#202123", "#45484b"
SPEED, CLUTTER = "#164C94", "#B23712"
SERIF = "STIXGeneral"
CALIBRATION = "Distance and speed are calibrated to the estimated start-to-end distance (47.65 m)."


def _read(path, *fields):
    with path.open(encoding="utf-8", newline="") as stream:
        data = np.asarray([[float(row[k]) for k in fields] for row in csv.DictReader(stream)])
    if len(data) < 2 or not np.isfinite(data).all() or np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError(f"{path.name} needs finite samples at increasing times.")
    return data.T


def _axes(ax, ylabel):
    ax.spines[["top", "right"]].set_visible(False)
    for edge in ("bottom", "left"):
        ax.spines[edge].set_color(INK)
        ax.spines[edge].set_linewidth(0.9)
    ax.tick_params(colors=INK, labelsize=11, length=4, width=0.9, pad=5)
    ax.set_ylabel(ylabel, fontsize=12.5, labelpad=9, color=INK)
    ax.yaxis.set_label_coords(-0.084, 0.5)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}".replace("-", "−")))


def _heading(ax, title, letter=None):
    if letter:
        ax.text(-0.098, 1.16, f"({letter})", fontfamily=SERIF, fontsize=17,
                color=INK, va="center", transform=ax.transAxes)
    ax.text(0, 1.16, title, fontfamily=SERIF, fontsize=18, fontweight="bold",
            color=INK, va="center", transform=ax.transAxes)


def _path(ax, forward, lateral):
    _axes(ax, "Lateral position (m)")
    ax.set_xlabel("Distance along route (m)", labelpad=6, fontsize=12.5, color=INK)
    ax.axhline(0, color="#777b7e", linewidth=0.9, linestyle=(0, (4, 3)))
    ax.plot(forward, lateral, color=INK, lw=2.2)
    ax.margins(x=0.025, y=0.14)
    for i, label, symbol, fill in [(0, "Start", "o", "white"), (-1, "End", "s", INK)]:
        ax.plot(forward[i], lateral[i], marker=symbol, ms=7.2, mec=INK,
                mew=1.45, mfc=fill, linestyle="none", zorder=4)
        ax.annotate(label, (forward[i], lateral[i]), (0, 10), textcoords="offset points",
                    ha="center", va="bottom", color=INK, fontsize=11)
    ax.text(1, 1.16, "Horizontal and vertical scales differ", ha="right", va="center",
            fontfamily=SERIF, fontsize=13, fontstyle="italic", color=SECONDARY,
            transform=ax.transAxes)


def _series(ax, times, values, duration, events, speed, shared=False):
    _axes(ax, "Speed (m/s)" if speed else "Clutter (%)")
    ax.set_xlim(0, duration)
    if shared and speed:
        ax.tick_params(axis="x", labelbottom=False)
    else:
        ax.set_xlabel("Time (s)", fontsize=12.5, color=INK, labelpad=6)
    if speed:
        ax.set_ylim(0, max(0.1, 1.09 * values.max()))
    else:
        # Show the 50% criterion even for recordings entirely below it.
        top = min(100, max(60, 10 * np.ceil((values.max() + 5) / 10)))
        ax.set_ylim(0, top)
        ax.set_yticks(np.arange(0, top + 1, 20))
        ax.axhline(50, color="#68696a", lw=1.05, linestyle=(0, (5, 3)))
    ax.plot(times, values, color=SPEED if speed else CLUTTER, lw=1.8, zorder=3)

    handles = []
    for direction, marker in [("increase", "^"), ("decrease", "v")]:
        xs = [float(row["time_s"]) for row in events if row["direction"] == direction]
        if not xs:
            continue
        for x in xs:
            ax.axvline(x, color="#737579", lw=1, linestyle=(0, (2, 2)), zorder=1)
        ax.plot(xs, np.full(len(xs), 1.005), transform=ax.get_xaxis_transform(),
                marker=marker, ms=7, color=INK, lw=0, clip_on=False, zorder=5)
        if speed or not shared:
            handles.append(Line2D([], [], marker=marker, ms=7, color=INK, lw=0,
                                  label=f"Clutter {direction}"))
    if not speed:
        handles.insert(0, Line2D([], [], linestyle=(0, (5, 3)), color="#68696a",
                                 lw=1.05, label="High clutter (50%)"))
    if handles:
        ax.legend(handles=handles, loc="center right", bbox_to_anchor=(1, 1.16),
                  ncols=len(handles), frameon=False, labelcolor=INK, fontsize=11,
                  handlelength=1.7 if not speed else 1, handletextpad=0.45,
                  borderaxespad=0, borderpad=0, columnspacing=1.55)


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

    with mpl.rc_context({"font.family": "DejaVu Sans", "lines.solid_capstyle": "round",
                         "path.simplify": False, "savefig.bbox": None}):
        summary = Figure(figsize=(11, 10), facecolor="white")
        panels = [
            ("trajectory", "Walking trajectory", 0.720),
            ("walking_speed", "Walking speed", 0.391),
            ("clutter", "Environmental clutter", 0.107),
        ]
        for i, (name, title, bottom) in enumerate(panels):
            single = Figure(figsize=(11, 4.05), facecolor="white")
            panel = summary.add_axes([0.126, bottom, 0.836, 0.199])
            separate = single.add_axes([0.126, 0.264, 0.836, 0.55])
            for ax in (panel, separate):
                shared = ax is panel
                _heading(ax, title, "abc"[i] if shared else None)
                if i == 0:
                    _path(ax, x, y)
                elif i == 1:
                    _series(ax, ts, v, duration, events, True, shared)
                else:
                    _series(ax, tc, c, duration, events, False, shared)
            note = CALIBRATION if i < 2 else "Clutter is the percentage of the fixed region outside the sidewalk mask."
            single.text(0.126, 0.031, note, color=SECONDARY, fontsize=12, fontfamily=SERIF)
            single.savefig(out / f"{name}.png", dpi=180)
        summary.text(0.126, 0.017, CALIBRATION, color=SECONDARY, fontsize=12, fontfamily=SERIF)
        summary.savefig(out / "summary.png", dpi=180)
