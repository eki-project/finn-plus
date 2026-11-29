#!/usr/bin/env python3
"""Poster figure: what lower parallelism does to the band-scanning designs (K = 8).

(a) LUTs over the parallelism of the classifier (fraction of the fully unrolled VGG-10)
    for the three implementations; PR is drawn from its synthesized LUTs up to the rest
    of its reserved region. Lower parallelism shrinks all three, but differently: weight
    switching streams its K weight sets from BRAM once the streams are narrow enough
    (LUTRAM at 1/4), so its distance to PR shrinks; co-location keeps K copies, each
    with costs that do not fold away (thresholds, window buffers, weight ROMs).
(b) Shortest dwell time T_min = t_sw / (1 - f / fps0) at which the PR design keeps up
    with f = 2000 frames/s, for the automatic floorplan and for the region pinned to the
    clock-region columns with the small configuration frames (compressed; the automatic
    1/4 region is uncompressed). A smaller region loads faster, but the folded designs
    also have less spare throughput to work off the backlog of a switch.

The folded designs reach less throughput than estimated (minimal FIFOs; 6.6 k instead
of 12.2 k frames/s at 1/16, 2.7 k instead of 4.1 k at 1/48), which raises their T_min.

Inputs: bandscan_runs.csv in <data dir> (pipelines 165819 and 166007).
Usage: fig_bandscan_tradeoff.py <data dir> <output path>
"""

import csv
import sys
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bandscan_model
import style

FOLDINGS = (("fortyeighth", "1/48"), ("sixteenth", "1/16"), ("quarter", "1/4"))
RATE = 2000.0
K = 8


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


def pick(runs: list[dict], mode: str, folding: str, placement: str = "auto") -> dict | None:
    """Return the K = 8 build of a mode, folding and placement."""
    return next(
        (
            r
            for r in runs
            if r["mode"] == mode
            and r["folding"] == folding
            and r["placement"] == placement
            and r["K"] == K
        ),
        None,
    )


def t_min_ms(run: dict) -> tuple[float, float]:
    """Return (t_sw, T_min) in ms of a PR build at the band-scanning rate."""
    l0 = run["latency0_ms"] * 1e-3
    t_sw = bandscan_model.reconfiguration_from_free_running(run["t_sw_ms"] * 1e-3, run["fps0"], l0)
    return t_sw * 1e3, bandscan_model.min_dwell(run["fps0"], RATE, t_sw) * 1e3


def main(data: Path, out: Path) -> None:
    """Draw the figure."""
    runs = read(data / "bandscan_runs.csv")
    fig, (ax_a, ax_b) = style.figure(aspect=0.5, ncols=2, gridspec_kw={"width_ratios": [3, 2]})
    xs = range(len(FOLDINGS))
    ticks = []
    for f, name in FOLDINGS:
        fps = pick(runs, "partial_reconfiguration", f)["fps0"]
        ticks.append(f"{name}\n{fps / 1e3:.1f} k fps")

    # (a) LUTs
    for mode in ("colocation", "weight_switching", "partial_reconfiguration"):
        m = style.MODES[mode]
        rs = [pick(runs, mode, f) for f, _ in FOLDINGS]
        ax_a.plot(xs, [r["lut"] for r in rs], "-", color=m["color"], marker=m["marker"], ms=10)
        if mode == "partial_reconfiguration":
            reserved = [r["lut"] - r["region_lut_impl"] + r["region_lut_capacity"] for r in rs]
            ax_a.fill_between(
                xs, [r["lut"] for r in rs], reserved, color=m["color"], alpha=0.2, lw=0
            )
    for x, (f, _) in zip(xs, FOLDINGS, strict=True):
        pr = pick(runs, "partial_reconfiguration", f)
        co = pick(runs, "colocation", f)
        ws = pick(runs, "weight_switching", f)
        # the co-location line rises to the right: label the middle point above-left
        middle = 0 < x < len(FOLDINGS) - 1
        ax_a.annotate(
            f"{co['lut'] / pr['lut']:.1f}x",
            (x, co["lut"]),
            xytext=(-10, 8) if middle else (0, 10),
            textcoords="offset points",
            ha="right" if middle else "center",
            fontsize=13,
            fontweight="bold",
        )
        ax_a.annotate(
            f"{ws['lut'] / pr['lut']:.1f}x\n+{ws['bram']:.0f} BRAM",
            (x, ws["lut"]),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=12,
            color="#333333",
        )
    ax_a.set_xticks(list(xs), ticks)
    ax_a.set_xlim(-0.3, len(FOLDINGS) - 0.55)
    ax_a.set_ylim(0, 430e3)
    ax_a.yaxis.set_major_formatter(FuncFormatter(style.si))
    ax_a.set_ylabel("LUTs (K = 8 bands)")
    ax_a.set_xlabel("Parallelism of one classifier")
    ax_a.grid(axis="x", visible=False)
    ax_a.set_title("(a) Area; labels: multiple of PR", loc="left", fontsize=15)

    # (b) T_min of the PR designs
    for placement, color, marker, mfc, label in (
        ("auto", style.ORANGE, "D", "white", "automatic floorplan"),
        ("pinned", style.VERMILLION, "o", style.VERMILLION, "pinned + compressed"),
    ):
        pts = []
        for x, (f, _) in zip(xs, FOLDINGS, strict=True):
            r = pick(runs, "partial_reconfiguration", f, placement)
            if r is not None:
                pts.append((x, *t_min_ms(r)))
        ax_b.plot(
            [p[0] for p in pts],
            [p[2] for p in pts],
            "-" if placement == "pinned" else "--",
            color=color,
            marker=marker,
            mfc=mfc,
            mew=2,
            ms=11,
            label=label,
        )
        for x, t_sw, t_min in pts:
            ax_b.annotate(
                rf"$t_{{sw}}$ {t_sw:.1f}",
                (x, t_min),
                xytext=(0, 11 if placement == "auto" else -13),
                textcoords="offset points",
                ha="center",
                va="bottom" if placement == "auto" else "top",
                fontsize=11,
                color="#333333",
            )
    ax_b.set_xticks(list(xs), [t.split("\n")[0] for t in ticks])
    ax_b.set_xlim(-0.35, len(FOLDINGS) - 0.65)
    ax_b.set_ylim(0, 22)
    ax_b.set_ylabel(r"Shortest dwell $T_{min}$ (ms)")
    ax_b.set_xlabel("Parallelism")
    ax_b.grid(axis="x", visible=False)
    ax_b.legend(loc="lower center", fontsize=12, framealpha=0.95)
    ax_b.set_title(r"(b) PR at 2000 frames/s", loc="left", fontsize=15)

    handles = [
        Line2D(
            [],
            [],
            color=style.MODES[m]["color"],
            marker=style.MODES[m]["marker"],
            label=style.MODES[m]["label"],
        )
        for m in ("colocation", "weight_switching", "partial_reconfiguration")
    ]
    handles.append(Patch(color=style.ORANGE, alpha=0.2, label="PR region reserved"))
    fig.legend(
        handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.98), frameon=False
    )
    fig.tight_layout()
    style.save(fig, out)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
