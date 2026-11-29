#!/usr/bin/env python3
"""Poster figure: what one partial reconfiguration costs, and how to make it cheaper.

(a) Measured time per switch over the partial bitstream size of every PR build: all lie on
    t_sw = bytes / 800 MB/s (32-bit ICAP at 200 MHz).
(b) Time per switch of four MVAU designs (ci/cfg/multi_dnn_switch_cost.yml) with the
    automatic floorplan, the best fixed placement and the best placement with bitstream
    compression. The bitstream size depends on the configuration columns the region
    covers, not on the LUTs it uses.

Inputs (``<data dir>``): switch_cost.csv, num_variants.csv, vgg10_layers.csv,
bandscan_runs.csv, snr_points.csv (written by the collection script from the CI reports).

Usage: fig_switch_cost.py <data dir> <output path without suffix>
"""

import csv
import numpy as np
import sys
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style

#: ICAP bandwidth in bytes/s
ICAP = 800e6
DESIGNS = (
    ("hls", 0.0, "HLS 32x32\ndense"),
    ("hls", 0.5, "HLS 32x32\n50 % zeros"),
    ("da", 0.0, "DA 64x64\ndense"),
    ("da", 0.5, "DA 64x64\n50 % zeros"),
)


def read(path: Path) -> list[dict]:
    """Return the rows of a CSV, numbers converted."""
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def points(data: Path) -> list[tuple[float, float, bool]]:
    """Return (bytes, t_sw in s, compressed) of every measured PR build."""
    out = []
    for r in read(data / "switch_cost.csv"):
        out.append((r["bitstream_bytes"], r["t_sw_ms"] * 1e-3, r["compressed"] == "True"))
    for name in ("num_variants.csv", "vgg10_layers.csv"):
        for r in read(data / name):
            if r.get("bitstream_bytes") and r.get("t_sw_ms"):
                out.append((r["bitstream_bytes"], r["t_sw_ms"] * 1e-3, False))
    for r in read(data / "bandscan_runs.csv"):
        if r["bitstream_bytes"]:
            # free-running, a switch first drains the frames in flight (L0 - 1/fps0, a
            # third of a millisecond at 1/48 parallelism): subtract it, as
            # bandscan_model.reconfiguration_from_free_running does
            drain = max(0.0, r["latency0_ms"] * 1e-3 - 1.0 / r["fps0"])
            out.append(
                (r["bitstream_bytes"], r["t_sw_ms"] * 1e-3 - drain, r.get("compressed") == "True")
            )
    return out


def main(data: Path, out: Path) -> None:
    """Draw the figure."""
    fig, (ax_a, ax_b) = style.figure(aspect=0.48, ncols=2, gridspec_kw={"width_ratios": [2, 3]})

    # (a) t_sw over bitstream bytes
    pts = points(data)
    x = np.array([p[0] for p in pts]) / 1e6
    y = np.array([p[1] for p in pts]) * 1e3
    comp = np.array([p[2] for p in pts])
    dev = np.abs(y / (x * 1e6 / ICAP * 1e3) - 1)
    line = np.linspace(0, max(x) * 1.05, 10)
    ax_a.plot(line, line * 1e6 / ICAP * 1e3, "-", color=style.GREY, lw=2, zorder=1)
    ax_a.plot(x[~comp], y[~comp], "o", color=style.BLACK, ms=8, label="uncompressed")
    ax_a.plot(x[comp], y[comp], "o", mfc="none", mec=style.BLACK, mew=1.8, ms=9, label="compressed")
    ax_a.annotate(
        f"bytes / 800 MB/s\n{len(pts)} builds, all within {dev.max() * 100:.1f} %",
        (max(x) * 0.42, max(x) * 0.42 * 1e6 / ICAP * 1e3),
        xytext=(10, -30),
        textcoords="offset points",
        fontsize=13,
        va="top",
    )
    ax_a.set_xlabel("Partial bitstream (MB)")
    ax_a.set_ylabel("Time per switch (ms)")
    ax_a.set_xlim(0, None)
    ax_a.set_ylim(0, None)
    ax_a.legend(loc="upper left", fontsize=12)
    ax_a.set_title("(a) Switch time = bitstream / ICAP", loc="left", fontsize=15)

    # (b) per design: auto floorplan, best placement, best + compression
    rows = read(data / "switch_cost.csv")
    width = 0.27
    cases = (
        ("automatic floorplan", style.SKY, None),
        ("best fixed placement", style.BLUE, None),
        ("best placement + compression", style.BLUE, "///"),
    )
    for i, (backend, sparsity, _label) in enumerate(DESIGNS):
        rs = [r for r in rows if r["backend"] == backend and r["sparsity"] == sparsity]
        auto = next(r for r in rs if r["placement"] == "auto" and r["compressed"] == "False")
        best = min((r for r in rs if r["compressed"] == "False"), key=lambda r: r["t_sw_ms"])
        best_c = min((r for r in rs if r["compressed"] == "True"), key=lambda r: r["t_sw_ms"])
        for j, (r, (_name, color, hatch)) in enumerate(
            zip((auto, best, best_c), cases, strict=True)
        ):
            ax_b.bar(
                i + (j - 1) * width,
                r["t_sw_ms"],
                width * 0.92,
                color=color if hatch is None else "white",
                edgecolor=color,
                hatch=hatch,
                lw=0 if hatch is None else 1.5,
            )
        gain = auto["t_sw_ms"] / best_c["t_sw_ms"]
        ax_b.annotate(
            f"{gain:.1f}x",
            (i + width, best_c["t_sw_ms"]),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=13,
            fontweight="bold",
        )
    ax_b.set_xticks(range(len(DESIGNS)), [d[2] for d in DESIGNS], fontsize=13)
    ax_b.set_ylim(0, 10.5)
    ax_b.set_ylabel("Time per switch (ms)")
    ax_b.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    ax_b.grid(axis="x", visible=False)
    handles = [
        Line2D(
            [],
            [],
            color=c,
            lw=0,
            marker="s",
            ms=14,
            mfc=c if h is None else "white",
            mec=c,
            label=n,
        )
        for n, c, h in cases
    ]
    ax_b.legend(handles=handles, loc="upper left", fontsize=12, ncol=1, framealpha=0.95)
    ax_b.set_title("(b) Placement and compression (MVAU)", loc="left", fontsize=15)
    fig.tight_layout()
    style.save(fig, out)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
