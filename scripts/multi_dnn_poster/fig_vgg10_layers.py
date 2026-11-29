#!/usr/bin/env python3
"""Poster figure: VGG-10 variants that differ in k layers (ci/cfg/multi_dnn_vgg10_layers.yml).

Two VGG-10 (RadioML, full parallelism) variants share all but k of their ten MVAU stages,
counted from the input ("front", e.g. a front end adapted to another receiver) or from the
output ("back", task-specific heads on a shared backbone). Partial reconfiguration (PR)
reloads one region holding the k differing stages; co-location builds both networks;
the multi-task design (back only) runs the shared backbone once and both heads on the same
input. Weight switching is drawn for k = all only (all layers switched). PR is drawn from
the synthesized LUTs up to the reserved region capacity, and labelled with the measured
time per switch.

Input: vgg10_layers.csv in <data dir>. Usage: fig_vgg10_layers.py <data dir> <output path>
"""

import csv
import sys
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style

KS = ("1", "2", "4", "all")
#: Label of the multi-task design (shared backbone, both heads)
C_MT = style.PURPLE


def read(path: Path) -> list[dict]:
    """Return the rows of the CSV, numbers converted."""
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            if k in ("k", "direction", "mode", "layout"):
                continue
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def pick(rows: list[dict], mode: str, direction: str, k: str, layout: str = "") -> dict | None:
    """Return the run of one mode, direction and k (k = all has no direction)."""
    for r in rows:
        d = "" if k == "all" else direction
        if (
            r["mode"] == mode
            and r["k"] == k
            and r["direction"] == d
            and (not layout or r["layout"] == layout)
        ):
            return r
    return None


def main(data: Path, out: Path) -> None:
    """Draw the figure."""
    rows = read(data / "vgg10_layers.csv")
    fig, axes = style.figure(aspect=0.5, ncols=2, sharey=True)
    c_co = style.MODES["colocation"]["color"]
    c_ws = style.MODES["weight_switching"]["color"]
    c_pr = style.MODES["partial_reconfiguration"]["color"]
    for ax, direction, title in zip(
        axes, ("front", "back"), ("First k layers differ", "Last k layers differ"), strict=True
    ):
        xs = range(len(KS))
        co = [
            pick(rows, "colocation", direction, k) or pick(rows, "colocation", "", "all")
            for k in KS
        ]
        ax.plot(xs, [r["lut"] for r in co], "-", color=c_co, marker="o", label="co-location")
        pr = [pick(rows, "pr", direction, k, "contiguous") for k in KS]
        ok = [(x, r) for x, r in zip(xs, pr, strict=True) if r and r.get("built") == "True"]
        px = [x for x, _ in ok]
        lut = [r["lut"] for _, r in ok]
        reserved = [r["lut"] - r["region_lut_impl"] + r["region_lut_capacity"] for _, r in ok]
        ax.fill_between(px, lut, reserved, color=c_pr, alpha=0.18, lw=0)
        ax.plot(px, lut, "--", color=c_pr, marker="D", ms=10)
        for x, r in ok:
            ax.annotate(
                f"$t_{{sw}}$\n{r['t_sw_ms']:.1f} ms",
                (x, r["lut"]),
                xytext=(0, -16),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=12,
                color="#333333",
            )
        for x, r in zip(xs, pr, strict=True):
            if r is not None and r.get("built") != "True":
                ax.plot(x, 103e3, "x", color=c_pr, ms=14, mew=3)
                ax.annotate(
                    "placement\nfailed",
                    (x, 103e3),
                    xytext=(0, -14),
                    textcoords="offset points",
                    ha="center",
                    va="top",
                    fontsize=12,
                    color="#333333",
                )
        if direction == "back":
            mt = [pick(rows, "multi_task", "back", k) for k in KS[:-1]]
            ax.plot(range(len(mt)), [r["lut"] for r in mt], "-", color=C_MT, marker="^", ms=10)
        ws = pick(rows, "weight_switching", "", "all")
        ax.plot(len(KS) - 1, ws["lut"], "s", color=c_ws, ms=11)
        ax.set_xticks(list(xs), [f"k = {k}" for k in KS])
        ax.set_title(title, loc="left", fontsize=15)
        ax.set_ylim(0, 240e3)
        ax.yaxis.set_major_formatter(FuncFormatter(style.si))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("LUTs")
    handles = [
        Line2D([], [], color=c_co, marker="o", label="Co-location (both networks)"),
        Line2D([], [], color=C_MT, marker="^", label="Multi-task (shared backbone, both heads)"),
        Line2D([], [], color=c_ws, marker="s", lw=0, label="Weight switching (all layers)"),
        Line2D([], [], color=c_pr, ls="--", marker="D", label="PR of the k layers"),
        Patch(color=c_pr, alpha=0.18, label="PR region reserved"),
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.98), frameon=False
    )
    fig.tight_layout()
    style.save(fig, out)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
