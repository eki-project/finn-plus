#!/usr/bin/env python3
"""Poster figure: SNR-adaptive RadioML on channel traces (ci/cfg/multi_dnn_snr.yml).

Three VGG-10 SNR specialists (low, mid, high SNR) are switched by a controller on the true
or the estimated SNR of 60 s channel traces (pedestrian, vehicle, static user with
interference). The board replays 64-run excerpts of the schedules with frames released in
real time (1024 samples at 1 MS/s: one frame per 1.024 ms). Worst-case latency per trace
over its switching rate, against the 20 ms deadline; labels give the share of frames that
miss it.

Input: snr_points.csv in <data dir>. Usage: fig_snr_traces.py <data dir> <output path>
"""

import csv
import sys
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style

#: Label offset (points) and alignment per schedule
OFFSETS = {
    "pedestrian_true": ((10, 8), "left"),
    "pedestrian_est": ((10, 0), "left"),
    "vehicle_true": ((10, 0), "left"),
    "vehicle_est": ((-12, 4), "right"),
    "static_interference_true": ((-12, -10), "right"),
    "static_interference_est": ((12, -6), "left"),
}
TRACES = {
    "pedestrian": "pedestrian",
    "vehicle": "vehicle",
    "static_interference": "interference",
}


def read(path: Path) -> list[dict]:
    """Return the rows of the CSV, numbers converted."""
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def ms(value: float, _pos: int | None = None) -> str:
    """Axis formatter for times in ms."""
    return f"{value:g} ms" if value < 1000 else f"{value / 1000:g} s"


def main(data: Path, out: Path) -> None:
    """Draw the figure."""
    rows = read(data / "snr_points.csv")
    fig, ax = style.figure(aspect=0.62)
    c_pr = style.MODES["partial_reconfiguration"]["color"]
    c_ws = style.MODES["weight_switching"]["color"]
    deadline = next(r["deadline_ms"] for r in rows if r["schedule"] == "pedestrian_true")
    pr = [r for r in rows if r["mode"] == "partial_reconfiguration"]
    t_sw = next(r["t_sw_ms"] for r in pr if r["schedule"] == "free_rr_20")
    for r in pr:
        name = r["schedule"]
        trace = next((t for t in TRACES if name.startswith(t)), None)
        if trace is None:
            continue
        estimated = name.endswith("_est")
        ax.plot(
            r["switches_per_s"],
            r["max_latency_ms"],
            "D",
            color=c_pr,
            mfc="white" if estimated else c_pr,
            mew=2,
            ms=12,
        )
        miss = r["deadline_miss_rate"] * 100
        late = "on time" if miss == 0 else f"{miss:.{0 if miss >= 1 else 1}f} % late"
        offset, align = OFFSETS[name]
        ax.annotate(
            f"{TRACES[trace]}\n{late}",
            (r["switches_per_s"], r["max_latency_ms"]),
            xytext=offset,
            textcoords="offset points",
            ha=align,
            va="center",
            fontsize=12,
            color="#333333",
        )
    ws = [
        r
        for r in rows
        if r["mode"] == "weight_switching" and r["schedule"].endswith(("_true", "_est"))
    ]
    ax.plot(
        [r["switches_per_s"] for r in ws],
        [r["max_latency_ms"] for r in ws],
        "s",
        color=c_ws,
        ms=9,
    )
    ax.axhline(deadline, color=style.VERMILLION, ls=":", lw=2)
    ax.annotate(
        f"deadline {deadline:g} ms",
        (2.5, deadline),
        xytext=(0, 5),
        textcoords="offset points",
        color=style.VERMILLION,
        fontsize=13,
    )
    ax.axhline(t_sw, color=style.GREY, ls="--", lw=1.5)
    ax.annotate(
        rf"$t_{{sw}}$ = {t_sw:.1f} ms",
        (280, t_sw),
        xytext=(0, -5),
        textcoords="offset points",
        va="top",
        ha="right",
        color="#333333",
        fontsize=13,
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(2, 300)
    ax.set_ylim(0.03, 400)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    ax.yaxis.set_major_formatter(FuncFormatter(ms))
    ax.set_xlabel("Variant switches per second (trace)")
    ax.set_ylabel("Worst-case latency")
    handles = [
        Line2D([], [], color=c_pr, marker="D", lw=0, ms=11, label="PR, controller on true SNR"),
        Line2D(
            [],
            [],
            color=c_pr,
            marker="D",
            lw=0,
            ms=11,
            mfc="white",
            mew=2,
            label="PR, estimated SNR",
        ),
        Line2D([], [], color=c_ws, marker="s", lw=0, ms=9, label="Weight switching (no stall)"),
    ]
    ax.legend(
        handles=handles, loc="lower right", bbox_to_anchor=(1, 0.14), fontsize=12, framealpha=0.95
    )
    style.save(fig, out)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
