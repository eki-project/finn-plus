#!/usr/bin/env python3
"""Poster figure: SNR-adaptive RadioML on channel traces (ci/cfg/multi_dnn_snr.yml).

Three VGG-10 SNR specialists (low, mid, high SNR) are switched by a controller on the true
or the estimated SNR of 60 s channel traces (pedestrian, vehicle, static user with
interference). The board replays 64-run excerpts of the schedules with frames released in
real time (1024 samples at 1 MS/s: one frame per 1.024 ms). Worst-case latency per trace
over its switching rate, against the 20 ms deadline, for three PR designs: the quarter-
parallelism region of the automatic floorplan (ci/cfg/multi_dnn_snr.yml; labels give the
share of frames that miss the deadline), the same region pinned to the clock-region
columns with the small configuration frames, and a 1/48-parallelism region pinned there
(both compressed, ci/cfg/multi_dnn_snr_rightsized.yml; neither misses a deadline).

Input: snr_points.csv in <data dir> (pipelines 165841 and 166009).
Usage: fig_snr_traces.py <data dir> <output path>
"""

import csv
import sys
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style

#: PR designs: folding, placement, colour, marker, size, legend label
DESIGNS = (
    ("quarter", "auto", style.ORANGE, "D", 12, "PR 1/4, auto floorplan"),
    ("quarter", "pinned", style.VERMILLION, "o", 11, "PR 1/4, pinned + compr."),
    ("fortyeighth", "pinned", style.PURPLE, "^", 12, "PR 1/48, pinned + compr."),
)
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
    fig, ax = style.figure(aspect=0.7)
    c_ws = style.MODES["weight_switching"]["color"]
    deadline = next(r["deadline_ms"] for r in rows if r["schedule"] == "pedestrian_true")
    handles = []
    for folding, placement, color, marker, size, label in DESIGNS:
        pr = [
            r
            for r in rows
            if r["mode"] == "partial_reconfiguration"
            and r["folding"] == folding
            and r["placement"] == placement
        ]
        t_sw = next(r["t_sw_ms"] for r in pr if r["schedule"] == "free_rr_20")
        handles.append(
            Line2D(
                [],
                [],
                color=color,
                marker=marker,
                lw=0,
                ms=size - 1,
                label=rf"{label}, $t_{{sw}}$ {t_sw:.1f} ms",
            )
        )
        for r in pr:
            name = r["schedule"]
            trace = next((t for t in TRACES if name.startswith(t)), None)
            if trace is None:
                continue
            estimated = name.endswith("_est")
            ax.plot(
                r["switches_per_s"],
                r["max_latency_ms"],
                marker,
                color=color,
                mfc="white" if estimated else color,
                mew=2,
                ms=size,
            )
            if (folding, placement) == ("quarter", "auto"):
                label_miss(ax, r, name, trace)
    ws = [
        r
        for r in rows
        if r["mode"] == "weight_switching"
        and r["folding"] == "quarter"
        and r["schedule"].endswith(("_true", "_est"))
    ]
    ax.plot(
        [r["switches_per_s"] for r in ws],
        [r["max_latency_ms"] for r in ws],
        "s",
        color=c_ws,
        ms=9,
    )
    ax.annotate(
        "pinned designs: no frame\nlate on any trace",
        (20, 4.5),
        ha="center",
        va="center",
        fontsize=12,
        color="#333333",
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
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(2, 300)
    ax.set_ylim(0.03, 400)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    ax.yaxis.set_major_formatter(FuncFormatter(ms))
    ax.set_xlabel("Variant switches per second (trace)")
    ax.set_ylabel("Worst-case latency")
    handles += [
        Line2D(
            [],
            [],
            color=style.GREY,
            marker="o",
            lw=0,
            ms=10,
            mfc="white",
            mew=2,
            label="hollow: controller on estimated SNR",
        ),
        Line2D([], [], color=c_ws, marker="s", lw=0, ms=9, label="Weight switching 1/4 (no stall)"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=2,
        frameon=False,
        fontsize=12,
        columnspacing=1.2,
        handletextpad=0.4,
    )
    style.save(fig, out)


def label_miss(ax: object, r: dict, name: str, trace: str) -> None:
    """Label a point of the automatically placed quarter design with its deadline misses."""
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


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
