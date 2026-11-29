"""Shared matplotlib style for the multi-DNN poster figures.

One colour per implementation style across all figures (Okabe-Ito, colour-blind safe),
poster-sized fonts and line widths, vector PDF plus 300 dpi PNG output.
"""

import matplotlib
from pathlib import Path

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text

#: Okabe-Ito palette
BLACK = "#000000"
ORANGE = "#E69F00"
SKY = "#56B4E9"
GREEN = "#009E73"
YELLOW = "#F0E442"
BLUE = "#0072B2"
VERMILLION = "#D55E00"
PURPLE = "#CC79A7"
GREY = "#7F7F7F"

#: Colour and marker per implementation style, used by every figure
MODES = {
    "colocation": {"label": "Spatial co-location", "color": BLACK, "marker": "o"},
    "weight_switching": {"label": "Weight switching", "color": BLUE, "marker": "s"},
    "partial_reconfiguration": {"label": "Partial reconfiguration", "color": ORANGE, "marker": "D"},
    "colocation_da": {"label": "Co-location, DA MVAU", "color": GREY, "marker": "o"},
    "partial_reconfiguration_da": {
        "label": "Partial reconfiguration, DA MVAU",
        "color": VERMILLION,
        "marker": "D",
    },
}

#: Width of one poster column in inches (A0 portrait, three columns) and a default aspect
COLUMN_WIDTH = 10.0
ASPECT = 0.62


def apply() -> None:
    """Set the poster rcParams."""
    plt.rcParams.update(
        {
            "font.size": 16,
            "axes.titlesize": 18,
            "axes.labelsize": 17,
            "xtick.labelsize": 15,
            "ytick.labelsize": 15,
            "legend.fontsize": 14,
            "lines.linewidth": 2.6,
            "lines.markersize": 9,
            "axes.linewidth": 1.2,
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def figure(width: float = COLUMN_WIDTH, aspect: float = ASPECT, **kwargs: object) -> tuple:
    """Return (fig, ax) of a poster-column-sized figure."""
    apply()
    return plt.subplots(figsize=(width, width * aspect), **kwargs)


def scale_text(fig: plt.Figure, factor: float) -> None:
    """Scale every text of the figure (ticks, labels, legend, annotations) by `factor`."""
    for text in fig.findobj(Text):
        text.set_fontsize(text.get_fontsize() * factor)


def save(fig: plt.Figure, path: Path) -> None:
    """Write `path`.pdf and `path`.png (300 dpi) and close the figure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=300)
    plt.close(fig)


def si(value: float, _pos: int | None = None) -> str:
    """Axis formatter: 1 K, 10 M, ..."""
    for unit, div in (("G", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(value) >= div:
            return f"{value / div:g} {unit}"
    return f"{value:g}"
