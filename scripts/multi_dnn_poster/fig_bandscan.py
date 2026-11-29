#!/usr/bin/env python3
"""Poster figures of the band-scanning use case (ci/cfg/multi_dnn_bandscan.yml).

A monitoring receiver scans K bands, dwelling T on each; every band has its own VGG-10
classifier, frames arrive in real time (2000 frames/s). Three implementations: all K
classifiers co-located, one classifier with K switchable weight sets (weight switching),
one partial-reconfiguration (PR) region reloaded at every band change.

Inputs (written from the CI reports by the collection script):
- ``bandscan_runs.csv``: one row per build (mode, K, folding, LUTs without the measurement
  shell, PR region capacity, fps0, switch time, power at the real-time rate).
- ``bandscan_points.csv``: one row per build and dwell time (throughput, worst-case
  latency, release backlog, deadline misses, power).

Outputs:
- ``<out>_cost``: LUTs and board power over K (two panels). PR is drawn as synthesized
  LUTs plus the rest of its reserved region (hatched), which no other logic can use.
  K = 16 is a linear extrapolation of the measured K = 4 and 8 (outline only).
- ``<out>_dwell``: worst-case latency over the dwell time, measured points against the
  queueing model of ``bandscan_model.py`` (no free parameters: fps0, L0 and t_sw are
  measured separately), for three PR designs: the quarter-parallelism region placed by
  the automatic floorplan (ci/cfg/multi_dnn_bandscan.yml), the same region pinned to the
  clock-region columns with the smaller configuration frames, and a 1/48-parallelism
  region pinned there (both compressed, ci/cfg/multi_dnn_bandscan_rightsized.yml).

Both CSVs may hold several pipelines (column ``pipeline``); a build is identified by
pipeline and run. The cost figure uses the automatically placed, uncompressed quarter
builds.

Usage: fig_bandscan.py <data dir> <output path prefix>
"""

import csv
import numpy as np
import sys
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bandscan_model
import style

#: Text scale and height/width ratio of the two poster figures (LUT-only cost, peak rate)
POSTER_TEXT_SCALE = 1.2
POSTER_ASPECT = 0.53
#: LUTs of the RFSoC 4x2 device (xczu48dr)
DEVICE_LUTS = 425_280
MODE_ORDER = ("colocation", "weight_switching", "partial_reconfiguration")
LABELS = {
    "colocation": "Co-location (K classifiers)",
    "weight_switching": "Weight switching (K weight sets)",
    "partial_reconfiguration": "Partial reconfiguration (1 region)",
}


def read(path: Path) -> list[dict]:
    """Return the rows of a CSV with numeric fields converted."""
    rows = []
    with path.open() as fh:
        for r in csv.DictReader(fh):
            for k, v in r.items():
                try:
                    r[k] = float(v)
                except (TypeError, ValueError):
                    pass
            rows.append(r)
    return rows


def kluts(value: float) -> str:
    """Return a LUT count rounded to thousands: 49 K."""
    return f"{value / 1e3:.0f} K"


def ms(value: float, _pos: int | None = None) -> str:
    """Axis formatter for times given in ms: 0.1 ms, 10 ms, 1 s."""
    if value >= 1000:
        return f"{value / 1000:g} s"
    return f"{value:g} ms"


def same_build(point: dict, run: dict) -> bool:
    """Return whether a dwell point belongs to the build."""
    return point["pipeline"] == run["pipeline"] and point["run"] == run["run"]


def baseline(run: dict) -> bool:
    """Return whether a build is one of the automatically placed, uncompressed ones."""
    return run["placement"] == "auto" and run["compressed"] == "False"


def cost(runs: list[dict], out: Path, power: bool = True) -> None:
    """Draw LUTs over K, and with ``power`` the board power at the real-time rate."""
    quarter = [r for r in runs if r["folding"] == "quarter" and baseline(r)]
    by = {(r["mode"], int(r["K"])): r for r in quarter}
    if power:
        fig, (ax_l, ax_p) = style.figure(aspect=0.5, ncols=2, gridspec_kw={"width_ratios": [3, 2]})
    else:
        fig, ax_l = style.figure(aspect=POSTER_ASPECT)
    width = 0.26
    ks_meas, k_ext = (4, 8), 16
    xs = {4: 0, 8: 1, 16: 2}

    # LUTs: measured K = 4, 8 and the extrapolation to K = 16
    for i, mode in enumerate(MODE_ORDER):
        color = style.MODES[mode]["color"]
        lut = {k: by[(mode, k)]["lut"] for k in ks_meas}
        slope = (lut[8] - lut[4]) / 4
        if mode == "partial_reconfiguration":
            slope = 0.0  # one region for any K
        lut[k_ext] = lut[8] + slope * (k_ext - 8)
        for k in (*ks_meas, k_ext):
            x = xs[k] + (i - 1) * width
            extrapolated = k == k_ext
            ax_l.bar(
                x,
                min(lut[k], 500e3),
                width * 0.92,
                color="none" if extrapolated else color,
                edgecolor=color,
                lw=2 if extrapolated else 0,
                ls="--" if extrapolated else "-",
            )
            if mode == "partial_reconfiguration":
                r = by[(mode, 8)]
                reserved = r["lut"] - r["region_lut_impl"] + r["region_lut_capacity"]
                ax_l.bar(
                    x,
                    reserved - lut[k],
                    width * 0.92,
                    bottom=lut[k],
                    color="none",
                    edgecolor=color,
                    hatch="///",
                    lw=0,
                )
            if k == 8 or (extrapolated and mode != "colocation"):
                ax_l.annotate(
                    kluts(lut[k]),
                    (x, lut[k]),
                    xytext=(0, 26 if mode == "partial_reconfiguration" else 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=12,
                )
            if extrapolated and mode == "colocation":
                ax_l.annotate(
                    f"{kluts(lut[k])}:\ndoes\nnot fit",
                    (x, 300e3),
                    ha="center",
                    va="center",
                    fontsize=12,
                    bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none"},
                )
                ax_l.annotate(
                    "",
                    (x, 498e3),
                    xytext=(x, 440e3),
                    arrowprops={"arrowstyle": "->", "lw": 2, "color": color},
                )
    ax_l.axhline(DEVICE_LUTS, color=style.VERMILLION, lw=2, ls=":")
    ax_l.annotate(
        f"device: {kluts(DEVICE_LUTS)} LUTs",
        (xs[4] - 1.5 * width, DEVICE_LUTS),
        xytext=(0, 4),
        textcoords="offset points",
        color=style.VERMILLION,
        fontsize=13,
    )
    ax_l.set_ylim(0, 500e3)
    ax_l.set_xticks([0, 1, 2], ["K = 4", "K = 8", "K = 16\n(extrapolated)"])
    ax_l.yaxis.set_major_formatter(FuncFormatter(style.si))
    ax_l.set_ylabel("LUTs")
    ax_l.grid(axis="x", visible=False)

    if power:
        # power at the real-time rate (measured K only). Co-location runs all K classifiers on
        # every frame (one input fork, no gating), so its power is an upper bound and drawn
        # as an outline; the PR saving is given against weight switching, which like PR runs
        # one classifier per frame.
        for i, mode in enumerate(MODE_ORDER):
            color = style.MODES[mode]["color"]
            for k in ks_meas:
                x = xs[k] + (i - 1) * width
                if mode == "colocation":
                    ax_p.bar(
                        x,
                        by[(mode, k)]["p_rt_w"],
                        width * 0.92,
                        facecolor="white",
                        edgecolor=color,
                        hatch="..",
                        lw=1.5,
                    )
                else:
                    ax_p.bar(x, by[(mode, k)]["p_rt_w"], width * 0.92, color=color)
        ax_p.annotate(
            "all K\nbusy",
            (xs[8] - width, by[("colocation", 8)]["p_rt_w"]),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=11,
            color="#333333",
            linespacing=0.95,
        )
        for k in ks_meas:
            p_ws = by[("weight_switching", k)]["p_rt_w"]
            p_pr = by[("partial_reconfiguration", k)]["p_rt_w"]
            ax_p.annotate(
                f"\N{MINUS SIGN}{(1 - p_pr / p_ws) * 100:.0f} %",
                (xs[k] + width, p_pr),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=12,
                fontweight="bold",
            )
        ax_p.text(
            0.02,
            0.98,
            "PR vs. weight switching",
            transform=ax_p.transAxes,
            ha="left",
            va="top",
            fontsize=11,
            color="#333333",
        )
        ax_p.set_xticks([0, 1], ["K = 4", "K = 8"])
        ax_p.set_ylabel("Board power at 2000 frames/s (W)")
        ax_p.set_ylim(0, 16)
        ax_p.set_yticks([0, 2, 4, 6, 8, 10, 12, 14])
        ax_p.grid(axis="x", visible=False)

    handles = [Patch(color=style.MODES[m]["color"], label=LABELS[m]) for m in MODE_ORDER]
    handles.append(
        Patch(
            facecolor="none",
            edgecolor=style.MODES["partial_reconfiguration"]["color"],
            hatch="///",
            label="PR region reserved, unused",
        )
    )
    fig.legend(
        handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.98), frameon=False
    )
    if not power:
        style.scale_text(fig, POSTER_TEXT_SCALE)
    fig.tight_layout()
    style.save(fig, out)


#: PR designs of the dwell figure: folding, placement, colour, marker, line, size, label
DWELL_SERIES = (
    ("quarter", "auto", style.ORANGE, "D", "-", 14, "PR 1/4, auto floorplan"),
    ("quarter", "pinned", style.VERMILLION, "o", "--", 11, "PR 1/4, pinned + compr."),
    ("fortyeighth", "pinned", style.PURPLE, "^", ":", 12, "PR 1/48, pinned + compr."),
)


#: Frames over which the instrumentation averages the latency it reports (avg_latency)
AVG_WINDOW_FRAMES = 64


def dwell(
    runs: list[dict],
    points: list[dict],
    out: Path,
    series: tuple = DWELL_SERIES,
    mean: bool = False,
) -> None:
    """Draw the worst-case latency over the dwell time, measured and modelled.

    With ``mean``, also the mean latency per frame: modelled, and measured where the
    instrumentation's moving average over the last AVG_WINDOW_FRAMES frames (read a few
    times per point) spans at least one dwell; at longer dwells the window holds part of
    a dwell only and the reads land at the same phase of the scan, so it is biased.
    """
    fig, ax = style.figure(aspect=0.78)
    c_ws = style.MODES["weight_switching"]["color"]
    c_co = style.MODES["colocation"]["color"]
    dense = np.geomspace(1.5, 150, 70)
    # with a single folding the parallelism is the same for every series: leave it out
    single = len({s[0] for s in series}) == 1

    # PR, K = 8 (K = 4 gives identical points: same region, same bitstream size)
    for folding, placement, color, marker, ls, size, label in series:
        run = next(
            r
            for r in runs
            if r["mode"] == "partial_reconfiguration"
            and r["folding"] == folding
            and r["placement"] == placement
            and r["K"] == 8
        )
        pts = sorted((p for p in points if same_build(p, run)), key=lambda p: p["dwell_ms"])
        f = pts[0]["release_fps"]
        l0 = run["latency0_ms"] * 1e-3
        t_sw = bandscan_model.reconfiguration_from_free_running(
            run["t_sw_ms"] * 1e-3, run["fps0"], l0
        )
        t_min = bandscan_model.min_dwell(run["fps0"], f, t_sw) * 1e3
        model = [
            bandscan_model.simulate(run["fps0"], f, t_sw, t * 1e-3, 8, l0)["max_latency_s"]
            for t in dense
        ]
        ax.plot(dense, np.array(model) * 1e3, ls, color=color, lw=2, alpha=0.8)
        if mean:
            model_mean = [
                bandscan_model.simulate(run["fps0"], f, t_sw, t * 1e-3, 8, l0)["mean_latency_s"]
                for t in dense
            ]
            ax.plot(dense, np.array(model_mean) * 1e3, ":", color=color, lw=1.6, alpha=0.9)
            window_ms = AVG_WINDOW_FRAMES / f * 1e3
            valid = [p for p in pts if p["dwell_ms"] <= window_ms]
            ax.plot(
                [p["dwell_ms"] for p in valid],
                [p["avg_latency_ms"] for p in valid],
                marker,
                color=color,
                mfc="white",
                mew=2,
                ms=size - 3,
                zorder=4,
            )
        ax.plot(
            [p["dwell_ms"] for p in pts],
            [p["max_latency_ms"] for p in pts],
            marker,
            color=color,
            ms=size,
            mec="white",
            mew=1.5,
            label=rf"{label.replace(' 1/4,', ',') if single else label}: "
            rf"$t_{{sw}}$ {t_sw * 1e3:.1f} ms, $T_{{min}}$ {t_min:.0f} ms",
            zorder=4,
        )

    # weight switching and co-location: no stall, latency of one frame at every dwell time
    # (identical points; co-location drawn hollow on top of weight switching)
    for mode, color, marker, fill in (
        ("weight_switching", c_ws, "s", c_ws),
        ("colocation", c_co, "o", "none"),
    ):
        run = next(
            r
            for r in runs
            if r["mode"] == mode and r["K"] == 8 and r["folding"] == "quarter" and baseline(r)
        )
        pts = sorted((p for p in points if same_build(p, run)), key=lambda p: p["dwell_ms"])
        ax.plot(
            [p["dwell_ms"] for p in pts],
            [p["max_latency_ms"] for p in pts],
            "-" if mode == "weight_switching" else "none",
            marker=marker,
            color=color,
            mfc=fill,
            ms=12 if mode == "colocation" else 8,
            mew=1.8,
            lw=1.6,
            label=f"{style.MODES[mode]['label']}{'' if single else ' 1/4'}: no stall",
        )
    ax.annotate(
        f"one frame = {pts[0]['max_latency_ms']:.2f} ms",
        (60, pts[0]["max_latency_ms"]),
        xytext=(0, 8),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=13,
        color="#333333",
    )

    # the input rate of every point and model line (the peak throughput only sets how
    # fast a backlog drains)
    rate = next(p["release_fps"] for p in points if p["mode"] == "partial_reconfiguration")
    peak = next(r["fps0"] for r in runs if r["mode"] == "partial_reconfiguration")
    ax.text(
        0.98,
        0.62,
        f"input: {rate:.0f} frames/s\n({rate / peak * 100:.0f} % of the {peak / 1e3:.1f} k/s peak)",
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=13,
        color="#333333",
    )
    ax.annotate(
        "below $T_{min}$ the backlog\ngrows without bound",
        (1.7, 40),
        ha="left",
        va="center",
        fontsize=13,
        color="#444444",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.5, 150)
    ax.set_ylim(0.02, 3e4)
    ax.xaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50, 100]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(ms))
    ax.yaxis.set_major_formatter(FuncFormatter(ms))
    ax.set_xlabel("Dwell time per band T")
    ax.set_ylabel("Latency: worst case and mean" if mean else "Worst-case latency")

    def inverse(v: np.ndarray) -> np.ndarray:
        """Convert between ms and Hz (1000 / v), safe at 0."""
        return 1e3 / np.maximum(np.asarray(v, dtype=float), 1e-9)

    top = ax.secondary_xaxis("top", functions=(inverse, inverse))
    top.xaxis.set_major_locator(FixedLocator([10, 20, 50, 100, 200, 500]))
    top.xaxis.set_minor_locator(NullLocator())
    top.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    top.set_xlabel("Band switches per second")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(
        Line2D([], [], color=style.GREY, lw=2, label="Lines: model, no fitted parameters")
    )
    if mean:
        handles += [
            Line2D(
                [], [], color=style.GREY, marker="o", ms=10, lw=2, label="filled, solid: worst case"
            ),
            Line2D(
                [],
                [],
                color=style.GREY,
                marker="o",
                ms=8,
                mfc="white",
                mew=2,
                ls=":",
                lw=1.6,
                label="hollow, dotted: mean per frame",
            ),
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


def load(runs: list[dict], points: list[dict], out: Path) -> None:
    """Draw the shortest dwell at which PR keeps up over the input frame rate (model).

    T_min = t_sw / (1 - f / fps0) from the measured t_sw and fps0 of the quarter designs;
    the bar at the measured rate spans the longest missed and the shortest kept-up dwell.
    """
    fig, ax = style.figure(aspect=0.62)
    fps0 = None
    # the measured brackets of the two designs sit side by side around the measured rate
    for (folding, placement, color, marker, ls, _size, label), shift in zip(
        DWELL_SERIES[:2], (-0.45, 0.45), strict=True
    ):
        run = next(
            r
            for r in runs
            if r["mode"] == "partial_reconfiguration"
            and r["folding"] == folding
            and r["placement"] == placement
            and r["K"] == 8
        )
        fps0 = run["fps0"]
        l0 = run["latency0_ms"] * 1e-3
        t_sw = bandscan_model.reconfiguration_from_free_running(run["t_sw_ms"] * 1e-3, fps0, l0)
        f = np.linspace(0, 0.998 * fps0, 400)
        ax.plot(
            f / 1e3,
            t_sw / (1 - f / fps0) * 1e3,
            ls,
            color=color,
            lw=2.5,
            label=rf"{label.replace(' 1/4,', ',')}: $t_{{sw}}$ {t_sw * 1e3:.1f} ms",
        )
        pts = sorted((p for p in points if same_build(p, run)), key=lambda p: p["dwell_ms"])
        rate = pts[0]["release_fps"]
        missed = max(p["dwell_ms"] for p in pts if p["deadline_miss_rate"] > 0)
        kept = min(p["dwell_ms"] for p in pts if p["deadline_miss_rate"] == 0)
        x = rate / 1e3 + shift
        ax.plot([x] * 2, [missed, kept], "-", color=color, lw=3, alpha=0.6)
        ax.plot(x, kept, marker, color=color, ms=10, mec="white", mew=1.5, zorder=4)
        ax.plot(x, missed, marker, color=color, ms=10, mfc="white", mew=2, zorder=4)
    ax.axvline(fps0 / 1e3, color=style.GREY, ls=":", lw=2)
    ax.annotate(
        f"peak rate {fps0 / 1e3:.1f} k/s:\nno dwell is long enough",
        (fps0 / 1e3, 4.5),
        xytext=(-8, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=12,
        color="#333333",
    )
    ax.annotate(
        "measured at 2 k/s:\nhollow missed, filled kept up",
        (2.5, 5),
        xytext=(10, -2),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=12,
        color="#333333",
    )
    ax.set_yscale("log")
    ax.set_xlim(0, fps0 / 1e3 * 1.04)
    ax.set_ylim(3, 1000)
    ax.yaxis.set_major_formatter(FuncFormatter(ms))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g} k"))
    ax.set_xlabel("Input frame rate f (frames/s)")
    ax.set_ylabel(r"Shortest dwell $T_{min}$ (PR keeps up)")
    top = ax.secondary_xaxis(
        "top", functions=(lambda v: v * 1e3 / fps0 * 100, lambda v: v * fps0 / 100 / 1e3)
    )
    top.xaxis.set_major_locator(FixedLocator([0, 25, 50, 75, 100]))
    top.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g} %"))
    top.set_xlabel("Load f / peak throughput")
    ax.legend(loc="upper left", fontsize=12, framealpha=0.95)
    style.save(fig, out)


#: ICAP bandwidth (32 bit at 200 MHz) in bytes/s
ICAP_BYTES_PER_S = 800e6


def peak(runs: list[dict], out: Path) -> None:
    """Draw the share of frames classified over the dwell time with input at the peak rate.

    With frames arriving as fast as the accelerator processes them (fps0) there is no
    spare capacity to work off a backlog, so the frames that arrive while PR reloads the
    region are dropped: PR classifies 1 - t_sw / T of them, and every classified frame
    waits one frame. t_sw comes from the partial bitstream size (bytes / 800 MB/s) plus
    the pipeline drain (L0 - 1/fps0, the region is busy when a band changes); free-running
    scans with 20 frames per band (frames always waiting) lie on these lines. Weight
    switching and co-location classify every frame: one line in both colours.
    """
    fig, ax = style.figure(aspect=POSTER_ASPECT)
    dense = np.geomspace(2, 200, 300)
    marks = (20, 100)
    for folding, placement, color, marker, ls, _size, label in DWELL_SERIES[:2]:
        run = next(
            r
            for r in runs
            if r["mode"] == "partial_reconfiguration"
            and r["folding"] == folding
            and r["placement"] == placement
            and r["K"] == 8
        )
        drain = max(0.0, run["latency0_ms"] * 1e-3 - 1.0 / run["fps0"])
        t_sw = run["bitstream_bytes"] / ICAP_BYTES_PER_S + drain
        ax.plot(
            dense,
            np.clip(1 - t_sw / (dense * 1e-3), 0, 1) * 100,
            ls,
            color=color,
            lw=2.5,
            label=rf"{label.replace(' 1/4,', ',')}: $t_{{sw}}$ {t_sw * 1e3:.1f} ms",
        )
        shares = [(1 - t_sw / (t * 1e-3)) * 100 for t in marks]
        ax.plot(marks, shares, marker, color=color, ms=8, mec="white", mew=1, zorder=4)
        for t, share in zip(marks, shares, strict=True):
            # the pinned label goes above its line, but close to it below the 100 % line
            above = (-12, 1) if share > 90 else (-8, 8)
            ax.annotate(
                f"{share:.0f} %",
                (t, share),
                xytext=(8, -12) if placement == "auto" else above,
                textcoords="offset points",
                ha="left" if placement == "auto" else "right",
                va="top" if placement == "auto" else "bottom",
                fontsize=12,
                color="#333333",
            )
    # weight switching and co-location coincide at 100 %: black line, blue dashes on top
    c_co = style.MODES["colocation"]["color"]
    c_ws = style.MODES["weight_switching"]["color"]
    (co_line,) = ax.plot([2, 200], [100, 100], "-", color=c_co, lw=3, zorder=2)
    (ws_line,) = ax.plot([2, 200], [100, 100], color=c_ws, lw=3, dashes=(4, 4), zorder=3)
    ax.annotate(
        "weight switching and co-location: every frame",
        (2.2, 100),
        xytext=(0, -8),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=12,
        color="#333333",
    )
    ax.set_xscale("log")
    ax.set_xlim(2, 200)
    ax.set_ylim(0, 108)
    ax.xaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50, 100, 200]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(ms))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g} %"))
    ax.set_xlabel("Dwell time per band T")
    ax.set_ylabel("Input frames classified")

    def inverse(v: np.ndarray) -> np.ndarray:
        """Convert between ms and Hz (1000 / v), safe at 0."""
        return 1e3 / np.maximum(np.asarray(v, dtype=float), 1e-9)

    top = ax.secondary_xaxis("top", functions=(inverse, inverse))
    top.xaxis.set_major_locator(FixedLocator([5, 10, 20, 50, 100, 200, 500]))
    top.xaxis.set_minor_locator(NullLocator())
    top.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    top.set_xlabel("Band switches per second")
    handles, labels = ax.get_legend_handles_labels()
    handles.append((co_line, ws_line))
    labels.append("Weight switching and co-location")
    ax.legend(
        handles,
        labels,
        handler_map={tuple: HandlerTuple(ndivide=1)},
        loc="lower right",
        fontsize=12,
        framealpha=0.95,
    )
    style.scale_text(fig, POSTER_TEXT_SCALE)
    style.save(fig, out)


def main(data: Path, out: Path) -> None:
    """Draw both figures."""
    runs = read(data / "bandscan_runs.csv")
    points = read(data / "bandscan_points.csv")
    cost(runs, out.with_name(out.name + "_cost"), power=False)
    cost(runs, out.with_name(out.name + "_cost_power"))
    dwell(runs, points, out.with_name(out.name + "_dwell"))
    # only the designs that reach their nominal throughput (the folded 1/48 design
    # runs at 2.7 k instead of 4.1 k frames/s)
    quarter = tuple(s for s in DWELL_SERIES if s[0] == "quarter")
    dwell(runs, points, out.with_name(out.name + "_dwell_quarter"), quarter)
    dwell(runs, points, out.with_name(out.name + "_dwell_quarter_mean"), quarter, mean=True)
    load(runs, points, out.with_name(out.name + "_load"))
    peak(runs, out.with_name(out.name + "_peak"))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
