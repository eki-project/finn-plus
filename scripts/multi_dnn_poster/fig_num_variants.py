#!/usr/bin/env python3
"""Poster figure: LUTs over the number of DNN variants N (ci/cfg/multi_dnn_num_variants.yml).

One MVAU layer at full parallelism, N variants with different weights, three ways:
co-location (N copies, from the rerun with merged output heads, ci/cfg/
multi_dnn_num_variants_coloc.yml), weight switching (one MAC array, N weight sets; HLS
only, at a quarter of the throughput for 64x64 because of the HLS stream width limit) and
partial reconfiguration (one region; drawn from the synthesized LUTs up to the reserved
region capacity). All designs run at the same throughput unless noted. LUTs exclude the
measurement shell.

Input: num_variants.csv in <data dir>. Usage: fig_num_variants.py <data dir> <output path>
"""

import csv
import sys
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style

SERIES = (
    ("colocation", "hls", "colocation", "-", "Co-location, HLS"),
    ("colocation", "da", "colocation_da", "-", "Co-location, DA"),
    ("weight_switching", "hls", "weight_switching", "-", "Weight switching, HLS"),
    ("partial_reconfiguration", "hls", "partial_reconfiguration", "--", "PR, HLS"),
    ("partial_reconfiguration", "da", "partial_reconfiguration_da", "--", "PR, DA"),
)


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


def main(data: Path, out: Path) -> None:
    """Draw the figure."""
    rows = [r for r in read(data / "num_variants.csv") if r["mode"] != "colocation_concat"]
    fig, axes = style.figure(aspect=0.5, ncols=2, sharey=False)
    for ax, size in zip(axes, (32, 64), strict=True):
        for mode, backend, key, ls, _label in SERIES:
            pts = sorted(
                (
                    r
                    for r in rows
                    if r["mode"] == mode and r["backend"] == backend and r["size"] == size
                ),
                key=lambda r: r["N"],
            )
            if not pts:
                continue
            m = style.MODES[key]
            n = [r["N"] for r in pts]
            lut = [r["lut"] for r in pts]
            ax.plot(n, lut, ls, color=m["color"], marker=m["marker"], ms=9)
            if mode == "partial_reconfiguration":
                reserved = [r["lut"] - r["region_lut_impl"] + r["region_lut_capacity"] for r in pts]
                ax.fill_between(n, lut, reserved, color=m["color"], alpha=0.18, lw=0)
            if mode == "weight_switching" and pts[0]["pe_simd_div"].startswith("[4"):
                ax.annotate(
                    "1/4 throughput",
                    (n[-1], lut[-1]),
                    xytext=(-4, 8),
                    textcoords="offset points",
                    ha="right",
                    fontsize=12,
                    color="#333333",
                )
        # ratio co-location / PR at N = 8 per backend
        for backend in ("hls", "da"):
            co = next(
                (
                    r
                    for r in rows
                    if r["mode"] == "colocation"
                    and r["backend"] == backend
                    and r["size"] == size
                    and r["N"] == 8
                ),
                None,
            )
            pr = next(
                (
                    r
                    for r in rows
                    if r["mode"] == "partial_reconfiguration"
                    and r["backend"] == backend
                    and r["size"] == size
                    and r["N"] == 8
                ),
                None,
            )
            if co and pr:
                ax.annotate(
                    f"{co['lut'] / pr['lut']:.0f}x PR",
                    (8, co["lut"]),
                    xytext=(12, 0),
                    textcoords="offset points",
                    fontsize=13,
                    fontweight="bold",
                    va="center",
                )
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_locator(FixedLocator([2, 4, 8]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
        ax.set_xlim(1.7, 13)
        ax.set_ylim(0, None)
        ax.yaxis.set_major_formatter(FuncFormatter(style.si))
        ax.set_xlabel("Variants N")
        ax.set_title(f"MVAU {size}x{size}, full parallelism", loc="left", fontsize=15)
    axes[0].set_ylabel("LUTs")
    handles = [
        Line2D(
            [],
            [],
            color=style.MODES[key]["color"],
            ls=ls,
            marker=style.MODES[key]["marker"],
            label=label,
        )
        for _m, _b, key, ls, label in SERIES
    ]
    handles.append(Patch(color=style.ORANGE, alpha=0.18, label="PR region reserved"))
    fig.legend(
        handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.98), frameon=False
    )
    fig.tight_layout()
    style.save(fig, out)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
