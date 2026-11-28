#!/usr/bin/env python3
"""Poster figure: LUTs over throughput of the multi-DNN MVAU sweep (paper Fig. 4 style).

Input: a runs CSV with one row per CI run (columns mode, parallelism, sparsity, lut,
samples_per_s0, samples_per_s_mux_max, t_switch_s), as written by the collection script
for ci/cfg/multi_dnn_mvau.yml. LUTs exclude the measurement shell; throughput is input
vectors per second (both DNNs for co-location). Partial reconfiguration is drawn as the
range from no switching to switching after every frame; it follows
tp(F) = tp0 * (1 - F * t_sw), which gives the break-even F_mux against weight switching.

Usage: fig_mvau_tradeoff.py <runs.csv> <output path without suffix> [sparsity]
"""

import csv
import numpy as np
import sys
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch, Polygon
from matplotlib.path import Path as MPath
from matplotlib.ticker import FuncFormatter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style


def load(path: Path, sparsity: float) -> dict[str, list[dict]]:
    """Return the runs of one sparsity, by mode, sorted by parallelism."""
    out: dict[str, list[dict]] = {}
    with path.open() as fh:
        for r in csv.DictReader(fh):
            if float(r["sparsity"]) != sparsity:
                continue
            for k in ("parallelism", "lut", "samples_per_s0"):
                r[k] = float(r[k])
            for k in ("t_switch_s", "samples_per_s_mux_max"):
                r[k] = float(r[k]) if r.get(k) else None
            out.setdefault(r["mode"], []).append(r)
    for v in out.values():
        v.sort(key=lambda r: r["parallelism"])
    return out


def ws_throughput_at(lut: float, ws: list[dict]) -> float | None:
    """Throughput the weight-switching curve reaches with `lut` LUTs (log-log)."""
    pts = sorted((r["lut"], r["samples_per_s0"]) for r in ws)
    for (l0, t0), (l1, t1) in zip(pts, pts[1:], strict=False):
        if l0 <= lut <= l1:
            a = (np.log(lut) - np.log(l0)) / (np.log(l1) - np.log(l0))
            return float(np.exp(np.log(t0) + a * (np.log(t1) - np.log(t0))))
    return None


def main(csv_path: Path, out: Path, sparsity: float = 0.0) -> None:
    """Draw the figure."""
    d = load(csv_path, sparsity)
    co, ws, pr = d["colocation"], d["weight_switching"], d["partial_reconfiguration"]
    fig, ax = style.figure(aspect=0.72)
    c_co = style.MODES["colocation"]["color"]
    c_ws = style.MODES["weight_switching"]["color"]
    c_pr = style.MODES["partial_reconfiguration"]["color"]

    x0 = np.array([r["samples_per_s0"] for r in pr])
    xm = np.array([r["samples_per_s_mux_max"] for r in pr])
    y = np.array([r["lut"] for r in pr])
    poly = np.column_stack([np.concatenate([x0, xm[::-1]]), np.concatenate([y, y[::-1]])])
    ax.add_patch(Polygon(poly, closed=True, color=c_pr, alpha=0.18, lw=0))
    ax.plot(xm, y, "--", color=c_pr, marker="<", ms=9, lw=2)
    ax.plot(x0, y, "--", color=c_pr, marker=">", ms=9, lw=2)

    # Pareto region over weight switching: the part of the PR range below its curve
    ws_pts = sorted((r["samples_per_s0"], r["lut"]) for r in ws)
    under = [(ws_pts[0][0] / 100, 1.0), (ws_pts[0][0] / 100, ws_pts[0][1]), *ws_pts]
    under += [(ws_pts[-1][0] * 100, ws_pts[-1][1]), (ws_pts[-1][0] * 100, 1.0)]
    clip = PathPatch(MPath([*under, under[0]], closed=True), transform=ax.transData)
    green = Polygon(poly, closed=True, color=style.GREEN, alpha=0.5, lw=0)
    ax.add_patch(green)
    green.set_clip_path(clip)

    breakeven = []
    for r in pr:
        t_star = ws_throughput_at(r["lut"], ws)
        if t_star is None or t_star >= r["samples_per_s0"] or not r["t_switch_s"]:
            continue
        breakeven.append(((1 - t_star / r["samples_per_s0"]) / r["t_switch_s"], t_star, r))
    if breakeven:
        lo, hi = min(breakeven, key=lambda b: b[0]), max(breakeven, key=lambda b: b[0])
        close = abs(np.log(lo[2]["lut"] / hi[2]["lut"])) < 0.15
        for (f_star, t_star, r), dy in ((lo, -16 if close else 6), (hi, 6)):
            ax.annotate(
                rf"$F_{{mux}} \leq$ {f_star:.0f} Hz",
                (t_star, r["lut"]),
                xytext=(-6, dy),
                textcoords="offset points",
                ha="right",
                va="bottom",
                color=style.GREEN,
                fontsize=14,
                fontweight="bold",
            )

    ax.plot([r["samples_per_s0"] for r in co], [r["lut"] for r in co], "-", color=c_co, marker="o")
    ax.plot([r["samples_per_s0"] for r in ws], [r["lut"] for r in ws], "-", color=c_ws, marker="s")
    for rows, key, color, dx, dy in (
        (ws, "samples_per_s0", c_ws, 6, -16),
        (pr, "samples_per_s0", c_pr, 6, -18),
    ):
        for r in rows:
            if r["parallelism"] in (1, 16, 256, 1024):
                ax.annotate(
                    f"{int(r['parallelism'])}",
                    (r[key], r["lut"]),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    color=color,
                    fontsize=12,
                )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(style.si))
    ax.yaxis.set_major_formatter(FuncFormatter(style.si))
    ax.set_xlabel("Throughput (samples/s)")
    ax.set_ylabel("LUTs")
    handles = [
        Line2D([], [], color=c_co, marker="o", label="Co-location (both DNNs)"),
        Line2D([], [], color=c_ws, marker="s", label="Weight switching"),
        Patch(color=c_pr, alpha=0.18, label=r"Partial reconfiguration, $F_{mux}$ range"),
        Line2D([], [], color=c_pr, ls="--", marker=">", label=r"$F_{mux} = 0$"),
        Line2D([], [], color=c_pr, ls="--", marker="<", label=r"$F_{mux}$ = every frame"),
        Patch(color=style.GREEN, alpha=0.5, label="PR beats weight switching"),
    ]
    ax.legend(handles=handles, loc="lower right", ncol=1, framealpha=0.9)
    style.save(fig, out)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 0.0)
