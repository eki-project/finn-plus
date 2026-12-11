"""Fidelity of short trainings (and of the zero-cost proxies) against a long training.

The searches and the first training stages rank candidates by the accuracy after a few
epochs. Whether that ranking agrees with the converged accuracy is measured by training the
same candidates several times with different epoch budgets (several ``finn nas groundtruth``
runs with the same seed, selection and count, which select the same candidates whatever
``--epochs`` is; the stage directories of ``finn nas train-fronts`` have the same layout).
This module compares the runs on the candidates they share: rank correlations between all
budgets, the overlap of the top-k sets, accuracy-vs-accuracy scatter plots, and the same
numbers for every zero-cost proxy against the longest training.
"""

from __future__ import annotations

import json
import math
import matplotlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from finn.nas.experiments.ground_truth import rank_correlations
from finn.nas.experiments.report import (
    DOUBLE,
    GRID,
    INK,
    MUTED,
    RC,
    SEQUENTIAL,
    SERIES,
    SINGLE,
    GroundTruthData,
    empty_axes,
    figure,
    finite,
    fmt,
    json_safe,
    legend_below,
    load_groundtruth,
    markdown_table,
    pretty,
    read_json,
    save_figure,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

#: Sizes of the top sets whose overlap with the longest training is reported.
TOP_KS = (5, 10, 20)


@dataclass
class FidelityRun:
    """One training of the candidates: its epoch budget and the rows."""

    label: str
    epochs: int
    data: GroundTruthData

    @property
    def accuracy(self) -> dict[str, float]:
        """Best validation accuracy by genotype hash (usable rows with a finite accuracy)."""
        result = {}
        for row in self.data.usable:
            value = row.get("train", {}).get("best_val_acc")
            if finite(value) and "hash" in row:
                result[row["hash"]] = float(value)
        return result


def run_epochs(directory: Path, data: GroundTruthData) -> int:
    """Epoch budget of a training directory: its configuration, else the longest run in it."""
    config = read_json(directory / "config.json") or {}
    epochs = ((config.get("config") or {}).get("train") or {}).get("epochs")
    if finite(epochs) and epochs > 0:
        return int(epochs)
    return max((int(r.get("train", {}).get("epochs_run") or 0) for r in data.rows), default=0)


def load_fidelity(directories: Sequence[str | Path]) -> list[FidelityRun]:
    """Load the training directories, sorted by epoch budget (the longest last)."""
    runs = []
    for directory in directories:
        data = load_groundtruth(directory)
        runs.append(FidelityRun("", run_epochs(Path(directory), data), data))
    runs.sort(key=lambda r: r.epochs)
    budgets = [r.epochs for r in runs]
    for run in runs:
        run.label = f"{run.epochs} epoch{'' if run.epochs == 1 else 's'}"
        if budgets.count(run.epochs) > 1:
            run.label += f" ({run.data.directory.name})"
    return runs


def rank_pair(a: dict[str, float], b: dict[str, float]) -> dict[str, Any]:
    """Spearman and Kendall correlation of two score tables over the hashes both have."""
    from scipy import stats

    common = sorted(set(a) & set(b))
    result: dict[str, Any] = {"n": len(common), "spearman": math.nan, "kendall": math.nan}
    xs, ys = [a[h] for h in common], [b[h] for h in common]
    if len(common) >= 3 and len(set(xs)) > 1 and len(set(ys)) > 1:
        result["spearman"] = float(stats.spearmanr(xs, ys).statistic)
        result["kendall"] = float(stats.kendalltau(xs, ys).statistic)
    return result


def correlation_matrix(runs: Sequence[FidelityRun]) -> dict[str, Any]:
    """Pairwise rank correlations of the best validation accuracy between the epoch budgets."""
    tables = [run.accuracy for run in runs]
    pairs = [[rank_pair(a, b) for b in tables] for a in tables]
    return {
        "labels": [run.label for run in runs],
        "n": [[cell["n"] for cell in row] for row in pairs],
        "spearman": [[cell["spearman"] for cell in row] for row in pairs],
        "kendall": [[cell["kendall"] for cell in row] for row in pairs],
    }


def top_k_overlap(predictor: dict[str, float], target: dict[str, float], k: int) -> tuple[int, int]:
    """How many of the best ``k`` by ``predictor`` are among the best ``k`` by ``target``.

    Both are score tables by hash (higher is better); only hashes in both count. Returns the
    overlap and the ``k`` actually used (smaller when fewer candidates are shared). Ties are
    broken by hash so the result is deterministic.
    """
    common = set(predictor) & set(target)
    used = min(k, len(common))
    top_predictor = set(sorted(common, key=lambda h: (-predictor[h], h))[:used])
    top_target = set(sorted(common, key=lambda h: (-target[h], h))[:used])
    return len(top_predictor & top_target), used


def proxy_tables(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Score table by hash of every proxy and size statistic of the training rows."""
    tables: dict[str, dict[str, float]] = {}
    for row in rows:
        if "hash" not in row:
            continue
        values = dict(row.get("proxies") or {})
        values["params"] = row.get("params")
        values["estimated_lut"] = (row.get("estimates") or {}).get("LUT")
        for name, value in values.items():
            if finite(value):
                tables.setdefault(name, {})[row["hash"]] = float(value)
    return tables


def signal_fidelity(
    runs: Sequence[FidelityRun], ks: Sequence[int] = TOP_KS
) -> list[dict[str, Any]]:
    """Every cheaper signal against the longest training: correlations and top-k overlaps.

    The signals are the shorter trainings (kind ``training``) and the zero-cost proxies and
    size statistics recorded with the longest one (kind ``proxy``). A proxy that correlates
    negatively is read in that direction for the top-k overlap (its lowest scores are its
    best candidates), so the overlap measures what a search using the proxy the right way
    round would keep.
    """
    if not runs:
        return []
    target = runs[-1].accuracy
    signals: list[tuple[str, str, dict[str, float]]] = [
        (run.label, "training", run.accuracy) for run in runs[:-1]
    ]
    signals += [
        (name, "proxy", table) for name, table in sorted(proxy_tables(runs[-1].data.usable).items())
    ]
    # The proxies' correlations are those of the ground-truth report of the longest run.
    proxy_stats = rank_correlations(runs[-1].data.usable).get("proxies", {})
    rows = []
    for name, kind, table in signals:
        stats = rank_pair(table, target)
        if kind == "proxy" and name in proxy_stats:
            known = proxy_stats[name]
            stats = {
                "n": known.get("n", 0),
                "spearman": known.get("spearman", math.nan),
                "kendall": known.get("kendall", math.nan),
            }
        sign = -1.0 if finite(stats["spearman"]) and stats["spearman"] < 0 else 1.0
        oriented = {h: sign * v for h, v in table.items()}
        rows.append(
            {
                "signal": name,
                "kind": kind,
                **stats,
                "top_k": {str(k): list(top_k_overlap(oriented, target, k)) for k in ks},
            }
        )
    trainings = [r for r in rows if r["kind"] == "training"]
    proxies = sorted(
        (r for r in rows if r["kind"] == "proxy"),
        key=lambda r: -abs(r["spearman"]) if finite(r["spearman"]) else 1.0,
    )
    return trainings + proxies


# --- figures -------------------------------------------------------------------------------


def fig_fidelity_matrix(matrix: dict[str, Any], out_dir: Path) -> list[Path]:
    """Heat map of the Spearman correlation between the epoch budgets, values in the cells."""
    labels = matrix["labels"]
    n = len(labels)
    with matplotlib.rc_context(RC):
        side = 1.3 + 0.55 * max(1, n)
        fig, ax = figure((max(SINGLE[0], side + 0.9), side))
        values = [[v if finite(v) else math.nan for v in row] for row in matrix["spearman"]]
        known = [v for row in values for v in row if finite(v)]
        if n < 2 or not known:
            empty_axes(ax, "fewer than two trainings to compare")
            return save_figure(fig, out_dir, "train_fidelity_correlation_matrix")
        low = min(0.5, math.floor(10 * min(known)) / 10)
        image = ax.imshow(values, cmap=SEQUENTIAL, vmin=low, vmax=1.0)
        ax.set_xticks(range(n), labels, rotation=30, ha="right")
        ax.set_yticks(range(n), labels)
        ax.grid(False)
        for i in range(n):
            for j in range(n):
                value = values[i][j]
                if not finite(value):
                    continue
                dark = (value - low) / (1.0 - low) > 0.55
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if dark else INK,
                )
        bar = fig.colorbar(image, ax=ax, pad=0.03)
        bar.set_label("Spearman \u03c1")
        bar.outline.set_visible(False)
        ax.set_title("Rank agreement between epoch budgets", loc="left")
    return save_figure(fig, out_dir, "train_fidelity_correlation_matrix")


def fig_fidelity_scatter(runs: Sequence[FidelityRun], out_dir: Path) -> list[Path]:
    """Accuracy after each shorter training against the accuracy after the longest."""
    shorter = list(runs[:-1])
    with matplotlib.rc_context(RC):
        columns = min(3, max(1, len(shorter)))
        rows = max(1, math.ceil(len(shorter) / columns))
        width = max(SINGLE[0], DOUBLE[0] * columns / 3)
        fig, axes = figure((width, 2.5 * rows), ncols=columns, nrows=rows)
        flat = [axes] if rows * columns == 1 else list(axes.flat)
        if not shorter:
            empty_axes(flat[0], "fewer than two trainings to compare")
            return save_figure(fig, out_dir, "train_fidelity_accuracy_scatter")
        target = runs[-1].accuracy
        for ax, run in zip(flat, shorter, strict=False):
            table = run.accuracy
            common = sorted(set(table) & set(target))
            if not common:
                empty_axes(ax, "no shared candidates")
                continue
            xs = [100 * table[h] for h in common]
            ys = [100 * target[h] for h in common]
            lo, hi = min(xs + ys), max(xs + ys)
            ax.plot([lo, hi], [lo, hi], color=GRID, linewidth=0.9, zorder=1)
            ax.scatter(xs, ys, color=SERIES[0], s=12, edgecolors="white", linewidths=0.4, zorder=2)
            rho = rank_pair(table, target)["spearman"]
            ax.set_xlabel(f"best val. accuracy, {run.label} (%)")
            ax.set_ylabel(f"{runs[-1].label} (%)")
            title = f"{run.label} (\u03c1={rho:.2f}, n={len(common)})" if finite(rho) else run.label
            ax.set_title(title, loc="left")
        for ax in flat[len(shorter) :]:
            ax.set_axis_off()
    return save_figure(fig, out_dir, "train_fidelity_accuracy_scatter")


def fig_fidelity_signals(
    signals: Sequence[dict[str, Any]], target_label: str, out_dir: Path
) -> list[Path]:
    """Spearman correlation of every cheaper signal with the longest training, as bars."""
    usable = [s for s in signals if finite(s["spearman"])]
    with matplotlib.rc_context(RC):
        fig, ax = figure((SINGLE[0], 1.0 + 0.2 * max(1, len(usable))))
        if not usable:
            empty_axes(ax, "no signal to compare")
            return save_figure(fig, out_dir, "train_fidelity_signals")
        ordered = sorted(usable, key=lambda s: s["spearman"])
        y = list(range(len(ordered)))
        colors = {"training": SERIES[0], "proxy": SERIES[1]}
        names = {"training": "short training", "proxy": "zero-cost proxy / size"}
        for kind in ("training", "proxy"):
            members = [(v, s) for v, s in zip(y, ordered, strict=True) if s["kind"] == kind]
            if members:
                ax.barh(
                    [v for v, _ in members],
                    [s["spearman"] for _, s in members],
                    height=0.7,
                    color=colors[kind],
                    label=names[kind],
                )
        ax.set_yticks(y, [pretty(s["signal"]) for s in ordered])
        ax.axvline(0, color=MUTED, linewidth=0.6)
        ax.set_xlim(-1.05, 1.05)
        ax.set_xlabel(f"Spearman \u03c1 with best val. accuracy, {target_label}")
        ax.grid(False, axis="y")
        legend_below(fig, ax)
        ax.set_title("Cheap signals vs. long training", loc="left")
    return save_figure(fig, out_dir, "train_fidelity_signals")


# --- tables --------------------------------------------------------------------------------


def _matrix_table(matrix: dict[str, Any], key: str) -> str:
    """One correlation matrix as markdown (``n`` in parentheses off the diagonal)."""
    labels = matrix["labels"]
    rows = []
    for i, label in enumerate(labels):
        cells = []
        for j in range(len(labels)):
            value = matrix[key][i][j]
            cells.append("1" if i == j else f"{fmt(value)} (n={matrix['n'][i][j]})")
        rows.append((label, *cells))
    return markdown_table(("", *labels), rows)


def fidelity_table(
    runs: Sequence[FidelityRun],
    matrix: dict[str, Any],
    signals: Sequence[dict[str, Any]],
    ks: Sequence[int] = TOP_KS,
) -> str:
    """Render the fidelity study as markdown: the runs, both matrices and the signal table."""
    text = "## Training fidelity\n\n" + markdown_table(
        ("training", "directory", "trained / usable", "median best val. accuracy"),
        [
            (
                run.label,
                run.data.directory.name,
                f"{len(run.data.rows)} / {len(run.data.usable)}",
                (
                    f"{100 * sorted(run.accuracy.values())[len(run.accuracy) // 2]:.1f} %"
                    if run.accuracy
                    else "n/a"
                ),
            )
            for run in runs
        ],
    )
    if len(runs) < 2:
        return text + "\nFewer than two trainings: nothing to compare.\n"
    text += "\nSpearman \u03c1 of the best validation accuracy between epoch budgets:\n\n"
    text += _matrix_table(matrix, "spearman")
    text += "\nKendall \u03c4:\n\n" + _matrix_table(matrix, "kendall")
    target = runs[-1].label
    text += (
        f"\nEvery cheaper signal against the longest training ({target}); top-k: how many of "
        "the best k by the signal are among the best k by the long training:\n\n"
    )
    text += markdown_table(
        ("signal", "kind", "n", "Spearman \u03c1", "Kendall \u03c4", *[f"top-{k}" for k in ks]),
        [
            (
                pretty(s["signal"]),
                s["kind"],
                s["n"],
                fmt(s["spearman"]),
                fmt(s["kendall"]),
                *[f"{s['top_k'][str(k)][0]} / {s['top_k'][str(k)][1]}" for k in ks],
            )
            for s in signals
        ],
    )
    text += (
        "\nA proxy with a negative correlation is read in that direction for the top-k "
        "overlap.\n"
    )
    return text


def fidelity_study(
    directories: Sequence[str | Path], ks: Sequence[int] = TOP_KS
) -> tuple[list[FidelityRun], dict[str, Any], list[dict[str, Any]]]:
    """Load the trainings and compute the correlation matrix and the signal table."""
    runs = load_fidelity(directories)
    return runs, correlation_matrix(runs), signal_fidelity(runs, ks)


def render_fidelity(
    directories: Sequence[str | Path], out_dir: str | Path, ks: Sequence[int] = TOP_KS
) -> list[Path]:
    """Render the fidelity study of several training directories into ``out_dir``.

    Writes ``train_fidelity_correlation_matrix``, ``train_fidelity_accuracy_scatter``,
    ``train_fidelity_signals`` (PDF and PNG), ``train_fidelity_summary.md`` and
    ``train_fidelity_summary.json``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs, matrix, signals = fidelity_study(directories, ks)
    paths = []
    paths += fig_fidelity_matrix(matrix, out_dir)
    paths += fig_fidelity_scatter(runs, out_dir)
    paths += fig_fidelity_signals(signals, runs[-1].label if runs else "", out_dir)
    table = out_dir / "train_fidelity_summary.md"
    table.write_text(fidelity_table(runs, matrix, signals, ks))
    numbers = out_dir / "train_fidelity_summary.json"
    numbers.write_text(
        json.dumps(
            json_safe(
                {
                    "runs": [
                        {
                            "label": run.label,
                            "epochs": run.epochs,
                            "directory": str(run.data.directory),
                            "usable": len(run.data.usable),
                        }
                        for run in runs
                    ],
                    "matrix": matrix,
                    "signals": signals,
                }
            ),
            indent=2,
        )
    )
    return [*paths, table, numbers]
