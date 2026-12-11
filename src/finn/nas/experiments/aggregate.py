"""Cross-seed aggregate report of the NAS experiments (``finn nas aggregate``).

One pipeline produces one result directory (one task and seed): ``sampling/``, one
``search_<arm>/`` per arm, ``groundtruth/`` and the output of ``finn nas train-fronts``. This
module reads several of them, groups them by task and arm and reports medians and ranges over
the seeds: feasibility per generation, distinct feasible candidates over the trials, a
hypervolume on normalized objectives (bounds fixed per task over everything that is
aggregated, so the numbers are comparable across seeds and arms of one quality signal),
empirical attainment surfaces of the final fronts, the outcome after training, the compute
spent and the proxy correlations. Five seeds give weak statistics: medians and ranges are
reported, no significance tests.
"""

from __future__ import annotations

import json
import math
import matplotlib
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from finn.nas.experiments.metrics import (
    Normalization,
    attainment_summary,
    fit_normalization,
    median_level,
    quality_label,
    record_resources,
    staircase_value,
)
from finn.nas.experiments.report import (
    DOUBLE,
    MUTED,
    RC,
    SINGLE,
    GroundTruthData,
    SamplingData,
    empty_axes,
    figure,
    finite,
    fmt,
    json_safe,
    legend_below,
    load_groundtruth,
    load_sampling,
    markdown_table,
    pretty,
    save_figure,
)
from finn.nas.experiments.report_fronts import (
    FLOOR_LUT,
    LUT_BUDGETS,
    FrontTrainingData,
    apply_rescored,
    budget_label,
    estimate_lookup,
    is_front_training,
    legacy_front_training,
    load_front_training,
    outcome_by_stage,
    rescored_totals,
    resolve_reference_lut,
    stage_series,
)
from finn.nas.experiments.report_search import (
    BASELINE_ARM,
    NORMALIZATION_FILE,
    VARIANT_SLOTS,
    SearchData,
    arm_styles,
    baseline_rate,
    cumulative_distinct_feasible,
    load_search,
    normalized_hypervolume,
    recorded_budget,
    search_costs,
)
from finn.nas.search import is_sentinel, quality_score

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from matplotlib.axes import Axes

    from finn.nas.search import SearchConfig

#: Feedback variant behind the directory names of the first studies.
OLD_ARM_BASES = {
    "nsga2_graded": "graded",
    "nsga2_binary": "binary",
    "nsga2_discard": "discard",
    "random": "random",
}


def canonical_arm(name: str, config: SearchConfig | None = None) -> str:
    """Arm name used for grouping: the directory names of the first studies are translated.

    ``nsga2_graded`` with a synflow objective becomes ``graded_synflow`` (likewise
    ``binary``, ``discard``, ``random``; the quality signal is taken from ``config``, synflow
    without one); every other name is an arm name already.
    """
    base = OLD_ARM_BASES.get(name)
    if base is None:
        return name
    kind, _, arg = (config.quality_spec if config is not None else "proxy:synflow").partition(":")
    return f"{base}_{arg if kind == 'proxy' else kind + arg}"


def arm_order(arms: Iterable[str]) -> list[str]:
    """Arms in a stable order: the pinned ones first, then by name, the baseline last."""
    return sorted(
        set(arms), key=lambda a: (a == BASELINE_ARM, VARIANT_SLOTS.get(a, len(VARIANT_SLOTS)), a)
    )


@dataclass
class ResultData:
    """The result directory of one pipeline (one task and seed)."""

    name: str
    directory: Path
    sampling: SamplingData | None = None
    #: Search runs by (canonical) arm name.
    searches: dict[str, SearchData] = field(default_factory=dict)
    groundtruth: GroundTruthData | None = None
    fronts: FrontTrainingData | None = None

    @property
    def task(self) -> str:
        """Task of the result: from a search or sampling configuration, ``cifar10`` otherwise."""
        for run in self.searches.values():
            return run.task
        if self.sampling is not None and (self.sampling.config.get("space") or {}).get("task"):
            return self.sampling.config["space"]["task"]
        if self.fronts is not None and self.fronts.config.get("task"):
            return self.fronts.config["task"]
        return "cifar10"

    @property
    def seed(self) -> int | None:
        """Seed of the pipeline, if a run configuration records one."""
        for run in self.searches.values():
            return run.config.seed
        return self.sampling.config.get("seed") if self.sampling is not None else None


def _rename_arms(data: FrontTrainingData, names: dict[str, str]) -> FrontTrainingData:
    """Translate the arm names of a front training in place (``names``: old -> canonical)."""
    data.membership = {h: [names.get(a, a) for a in arms] for h, arms in data.membership.items()}
    for stage in data.stages:
        for row in stage.rows:
            if row.get("arms"):
                row["arms"] = [names.get(a, a) for a in row["arms"]]
    return data


def load_result(name: str, directory: str | Path) -> ResultData:
    """Load a result directory; whatever part of it is missing is left out.

    The records are read slim (see ``report.slim_record``). The ``train-fronts`` output is
    the first sub-directory with its ``config.json``; a result of the first studies
    (``groundtruth/`` plus ``groundtruth_front/``) is read as a single training stage. The
    totals of a ``rescore/`` directory (``finn nas rescore``) are added to the records as
    further cost models.
    """
    directory = Path(directory)
    result = ResultData(name, directory)
    if (directory / "sampling" / "samples.jsonl").exists():
        result.sampling = load_sampling(directory / "sampling", slim=True)
    names: dict[str, str] = {}
    subdirectories = sorted(d for d in directory.iterdir() if d.is_dir())
    for sub in subdirectories:
        if sub.name.startswith("search_") and (sub / "records.jsonl").exists():
            run = load_search(sub, slim=True)
            names[run.name] = canonical_arm(run.name, run.config)
            run.name = names[run.name]
            result.searches[run.name] = run
    runs: list[Any] = list(result.searches.values())
    if result.sampling is not None:
        runs.append(result.sampling)
    apply_rescored(runs, rescored_totals(directory / "rescore"))
    if (directory / "groundtruth" / "training.jsonl").exists():
        result.groundtruth = load_groundtruth(directory / "groundtruth")
    trained = [sub for sub in subdirectories if is_front_training(sub)]
    if trained:
        result.fronts = _rename_arms(load_front_training(trained[0]), names)
    elif (directory / "groundtruth_front" / "training.jsonl").exists():
        result.fronts = _rename_arms(
            legacy_front_training(
                directory / "groundtruth" if result.groundtruth is not None else None,
                directory / "groundtruth_front",
            ),
            names,
        )
    return result


# --- statistics over seeds -----------------------------------------------------------------


def quantile(values: Sequence[float], q: float) -> float:
    """Quantile ``q`` in [0, 1] of ``values`` with linear interpolation (NaN if empty)."""
    ordered = sorted(values)
    if not ordered:
        return math.nan
    position = q * (len(ordered) - 1)
    lower = math.floor(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def band_over_seeds(curves: Sequence[Sequence[float]], band: str = "minmax") -> dict[str, Any]:
    """Median and band of several per-seed curves, point by point.

    The curves are cut to their common length, so every point is a statistic over all seeds
    (search runs can differ in their number of generations). ``band`` is ``"minmax"`` (the
    range over the seeds) or ``"iqr"`` (first to third quartile).
    """
    curves = [list(c) for c in curves if len(c)]
    length = min((len(c) for c in curves), default=0)
    columns = [[c[i] for c in curves] for i in range(length)]
    low_q, high_q = (0.25, 0.75) if band == "iqr" else (0.0, 1.0)
    return {
        "seeds": len(curves),
        "median": [statistics.median(col) for col in columns],
        "low": [quantile(col, low_q) for col in columns],
        "high": [quantile(col, high_q) for col in columns],
    }


def spread(values: Iterable[Any], style: str = "number", digits: int = 3) -> str:
    """``median [min, max]`` of the finite ``values`` for a table cell (``n/a`` if none).

    ``style``: ``"number"``, ``"rate"`` (a fraction shown in percent) or ``"percent"``
    (already in percent).
    """
    usable = [float(v) for v in values if finite(v)]
    if not usable:
        return "n/a"
    numbers = (statistics.median(usable), min(usable), max(usable))
    if style == "number":
        median, low, high = (fmt(v, digits) for v in numbers)
        return f"{median} [{low}, {high}]"
    scale = 100.0 if style == "rate" else 1.0
    median, low, high = (f"{scale * v:.1f}" for v in numbers)
    return f"{median} % [{low}, {high}]"


# --- per-task aggregation ------------------------------------------------------------------


@dataclass
class AggregateOptions:
    """Settings of the aggregate report."""

    #: Upper LUT bound of the normalized hypervolume and reference of the outcome
    #: hypervolume (default: the recorded budget, else the largest candidate).
    reference_lut: float | None = None
    #: Cost model behind the resource axes (default: every record's own).
    cost_model: str | None = None
    budgets: Sequence[float] = LUT_BUDGETS
    floor_lut: float = FLOOR_LUT
    #: ``"minmax"`` or ``"iqr"``: the band drawn around the median curves.
    band: str = "minmax"


def front_plane_points(run: SearchData, cost_model: str | None = None) -> list[tuple[float, float]]:
    """(LUTs, quality) of the feasible trials of a run with real values of its quality signal."""
    points = []
    for record in run.records:
        if not record.result.feasible:
            continue
        score = quality_score(record, run.quality)
        lut = record_resources(record, cost_model).get("LUT")
        if score is not None and not is_sentinel(score) and finite(lut) and lut > 0:
            points.append((float(lut), float(score)))
    return points


def aggregate_search(
    results: Sequence[ResultData], options: AggregateOptions
) -> tuple[dict[str, Any], Normalization]:
    """Search metrics of one task per arm, each as a list over the seeds, plus the bounds.

    Per arm: ``quality``, ``results`` (names), the scalar lists ``feasibility_rate``,
    ``last_generation_rate``, ``distinct_feasible``, ``front_size``, ``hypervolume``,
    ``hypervolume_3d``, ``oracle_cpu_hours``, ``train_gpu_hours`` and the bands
    ``feasibility_per_generation``, ``cumulative_feasible``, ``hypervolume_per_generation``
    and ``attainment`` (best, median and worst surface in the LUT/quality plane).
    """
    runs = [run for result in results for run in result.searches.values()]
    normalization = fit_normalization(
        [(run.quality, run.records) for run in runs],
        reference_lut=options.reference_lut,
        budget=recorded_budget(runs),
        cost_model=options.cost_model,
    )
    arms: dict[str, dict[str, Any]] = {}
    for arm in arm_order(a for result in results for a in result.searches):
        members = [(r.name, r.searches[arm]) for r in results if arm in r.searches]
        hypervolumes = [
            normalized_hypervolume(run, normalization, options.cost_model) for _, run in members
        ]
        costs = [search_costs(run) for _, run in members]
        generations = [run.summary.get("generations", []) for _, run in members]
        arms[arm] = {
            "quality": members[0][1].quality,
            "label": members[0][1].label,
            "results": [name for name, _ in members],
            "feasibility_rate": [run.summary.get("feasibility_rate") for _, run in members],
            "last_generation_rate": [
                g[-1]["feasibility_rate"] if g else math.nan for g in generations
            ],
            "distinct_feasible": [run.summary.get("distinct_feasible") for _, run in members],
            "front_size": [run.summary.get("pareto_front_size") for _, run in members],
            "hypervolume": [hv["final"] for hv in hypervolumes],
            "hypervolume_3d": [hv["final_3d"] for hv in hypervolumes],
            "oracle_cpu_hours": [c["oracle_cpu_hours"] for c in costs],
            "train_gpu_hours": [c["train_gpu_hours"] for c in costs],
            "feasibility_per_generation": band_over_seeds(
                [[g["feasibility_rate"] for g in gens] for gens in generations], options.band
            ),
            "cumulative_feasible": band_over_seeds(
                [cumulative_distinct_feasible(run.records) for _, run in members], options.band
            ),
            "hypervolume_per_generation": band_over_seeds(
                [hv["per_generation"] for hv in hypervolumes], options.band
            ),
            "attainment": attainment_summary(
                [front_plane_points(run, options.cost_model) for _, run in members]
            ),
        }
    return arms, normalization


def aggregate_sampling(results: Sequence[ResultData], band: str = "minmax") -> dict[str, Any]:
    """Aggregate the sampling baseline of one task over the seeds (empty without sampling)."""
    samplings = [r.sampling for r in results if r.sampling is not None and r.sampling.records]
    if not samplings:
        return {}
    return {
        "results": [r.name for r in results if r.sampling is not None and r.sampling.records],
        "feasibility_rate": [baseline_rate(s) for s in samplings],
        "distinct_feasible": [len({r.hash for r in s.feasible}) for s in samplings],
        "samples": [len(s.records) for s in samplings],
        "oracle_cpu_hours": [sum(r.seconds for r in s.records) / 3600.0 for s in samplings],
        "cumulative_feasible": band_over_seeds(
            [cumulative_distinct_feasible(s.records) for s in samplings], band
        ),
    }


def aggregate_outcome(results: Sequence[ResultData], options: AggregateOptions) -> dict[str, Any]:
    """Outcome after training per stage and arm, each metric as a list over the seeds.

    The hypervolume reference is fixed for the task: the explicit one, else the recorded LUT
    budget, else the largest trained candidate of all results. Returns ``{"reference_lut",
    "reference_source", "stages": {label: {"arms": {arm: {metric: [per seed]}},
    "attainment": {arm: surfaces}}}}`` (empty without trained fronts).
    """
    trained = [r for r in results if r.fronts is not None and r.fronts.stages]
    if not trained:
        return {}
    lookups = {}
    for result in trained:
        runs: list[Any] = list(result.searches.values())
        if result.sampling is not None:
            runs.append(result.sampling)
        lookups[result.name] = (
            estimate_lookup(runs, options.cost_model) if options.cost_model else None
        )
    series = {
        (result.name, stage.label): stage_series(
            result.fronts, stage, options.cost_model, lookups[result.name]
        )[0]
        for result in trained
        for stage in result.fronts.stages  # type: ignore[union-attr]
    }
    budget = recorded_budget([run for r in trained for run in r.searches.values()])
    for result in trained:
        for resource, value in result.fronts.resource_budget.items():  # type: ignore[union-attr]
            budget[resource] = max(budget.get(resource, 0.0), float(value))
    reference, source = resolve_reference_lut(
        options.reference_lut,
        budget,
        (lut for per in series.values() for s in per for lut in s.luts),
    )
    stages: dict[str, dict[str, Any]] = {}
    for result in trained:
        outcome = outcome_by_stage(
            result.fronts,  # type: ignore[arg-type]
            options.budgets,
            reference,
            options.floor_lut,
            options.cost_model,
            lookups[result.name],
        )
        for stage in outcome["stages"].values():
            entry = stages.setdefault(stage["label"], {"arms": {}, "points": {}})
            for arm, metrics in stage["arms"].items():
                per_arm = entry["arms"].setdefault(arm, {"results": []})
                per_arm["results"].append(result.name)
                for key, value in metrics.items():
                    if key == "best_within":
                        for limit, accuracy in value.items():
                            per_arm.setdefault(f"best_within_{limit}", []).append(accuracy)
                    else:
                        per_arm.setdefault(key, []).append(value)
            for s in series[(result.name, stage["label"])]:
                entry["points"].setdefault(s.name, []).append([(p[0], p[2]) for p in s.points])
    for entry in stages.values():
        entry["attainment"] = {
            arm: attainment_summary([p for p in runs if p]) for arm, runs in entry["points"].items()
        }
        del entry["points"]
    return {"reference_lut": reference, "reference_source": source, "stages": stages}


def aggregate_proxies(results: Sequence[ResultData]) -> dict[str, dict[str, list[float]]]:
    """Proxy correlations of the ground-truth runs: per proxy the values over the seeds."""
    proxies: dict[str, dict[str, list[float]]] = {}
    for result in results:
        if result.groundtruth is None:
            continue
        for name, stats in result.groundtruth.summary.get("proxies", {}).items():
            if not finite(stats.get("spearman")):
                continue
            entry = proxies.setdefault(name, {"n": [], "spearman": [], "kendall": []})
            entry["n"].append(stats.get("n", 0))
            entry["spearman"].append(stats["spearman"])
            entry["kendall"].append(stats.get("kendall", math.nan))
    return proxies


# --- figures -------------------------------------------------------------------------------


def _draw_band(
    ax: Axes,
    band: dict[str, Any],
    style: tuple[str, str],
    label: str,
    scale: float = 1.0,
    first: int = 0,
) -> bool:
    """Median line with a translucent band of one arm; False when there is nothing to draw."""
    median = band.get("median") or []
    if not median:
        return False
    xs = list(range(first, first + len(median)))
    color, marker = style
    ax.fill_between(
        xs,
        [scale * v for v in band["low"]],
        [scale * v for v in band["high"]],
        color=color,
        alpha=0.16,
        linewidth=0,
    )
    ax.plot(
        xs,
        [scale * v for v in median],
        color=color,
        marker=marker,
        markevery=max(1, len(xs) // 10),
        markersize=3.2,
        markeredgecolor="white",
        markeredgewidth=0.4,
        label=f"{label} (n={band['seeds']})",
    )
    return True


def _band_note(band: str) -> str:
    """Words for the band in a title."""
    return "IQR" if band == "iqr" else "range"


def fig_aggregate_feasibility(
    task: str,
    arms: dict[str, dict[str, Any]],
    sampling: dict[str, Any],
    styles: dict[str, tuple[str, str]],
    out_dir: Path,
    band: str,
) -> list[Path]:
    """Feasibility rate per generation: median and band over the seeds per arm."""
    name = f"aggregate_{task}_feasibility_per_generation"
    with matplotlib.rc_context(RC):
        fig, ax = figure((SINGLE[0], 2.8))
        drawn = False
        for arm, data in arms.items():
            drawn |= _draw_band(
                ax, data["feasibility_per_generation"], styles[arm], pretty(arm), scale=100.0
            )
        if not drawn:
            empty_axes(ax, "no generations recorded")
            return save_figure(fig, out_dir, name)
        rates = [100 * r for r in sampling.get("feasibility_rate", []) if finite(r)]
        if rates:
            ax.axhspan(min(rates), max(rates), color=MUTED, alpha=0.15, linewidth=0)
            ax.axhline(
                statistics.median(rates),
                color=MUTED,
                linestyle="--",
                linewidth=0.9,
                label=f"random sampling ({statistics.median(rates):.1f} %, n={len(rates)})",
            )
        ax.set_xlabel("generation")
        ax.set_ylabel("feasible trials (%)")
        ax.set_ylim(0, 102)
        ax.xaxis.get_major_locator().set_params(integer=True)
        legend_below(fig, ax)
        ax.set_title(f"Feasibility per generation (median, {_band_note(band)})", loc="left")
    return save_figure(fig, out_dir, name)


def fig_aggregate_cumulative(
    task: str,
    arms: dict[str, dict[str, Any]],
    sampling: dict[str, Any],
    styles: dict[str, tuple[str, str]],
    out_dir: Path,
    band: str,
) -> list[Path]:
    """Distinct feasible candidates over the trials spent: median and band over the seeds."""
    name = f"aggregate_{task}_cumulative_feasible"
    with matplotlib.rc_context(RC):
        fig, ax = figure((SINGLE[0], 2.8))
        drawn = False
        for arm, data in arms.items():
            drawn |= _draw_band(ax, data["cumulative_feasible"], styles[arm], pretty(arm), first=1)
        reference = sampling.get("cumulative_feasible") or {}
        if reference.get("median"):
            xs = range(1, len(reference["median"]) + 1)
            ax.fill_between(
                xs, reference["low"], reference["high"], color=MUTED, alpha=0.15, linewidth=0
            )
            ax.plot(
                xs,
                reference["median"],
                color=MUTED,
                linestyle="--",
                linewidth=0.9,
                label=f"random sampling (n={reference['seeds']})",
            )
            drawn = True
        if not drawn:
            empty_axes(ax, "no records")
            return save_figure(fig, out_dir, name)
        ax.set_xlabel("trials")
        ax.set_ylabel("distinct feasible candidates")
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        legend_below(fig, ax)
        ax.set_title(f"Feasible candidates found (median, {_band_note(band)})", loc="left")
    return save_figure(fig, out_dir, name)


def _by_quality(arms: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
    """Arm names grouped by their quality signal, in arm order."""
    groups: dict[str, list[str]] = {}
    for arm, data in arms.items():
        groups.setdefault(data["quality"], []).append(arm)
    return groups


def _panels(count: int, height: float = 2.8) -> tuple[Any, list[Any]]:
    """Create a figure with ``count`` panels side by side (at most three per row)."""
    columns = min(3, max(1, count))
    rows = max(1, math.ceil(count / columns))
    width = SINGLE[0] if columns == 1 else DOUBLE[0] * columns / 2 if columns == 2 else 10.2
    fig, axes = figure((width, height * rows), ncols=columns, nrows=rows)
    flat = [axes] if rows * columns == 1 else list(axes.flat)
    for ax in flat[count:]:
        ax.set_axis_off()
    return fig, flat[: max(1, count)]


def _shared_legend(fig: Any, axes: Sequence[Any], ncols: int = 2) -> None:
    """One legend underneath all panels with every distinct entry once."""
    entries: dict[str, Any] = {}
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
            entries.setdefault(label, handle)
    if entries:
        fig.legend(
            list(entries.values()), list(entries.keys()), loc="outside lower center", ncols=ncols
        )


def fig_aggregate_hypervolume(
    task: str,
    arms: dict[str, dict[str, Any]],
    styles: dict[str, tuple[str, str]],
    out_dir: Path,
    band: str,
) -> list[Path]:
    """Draw the normalized hypervolume per generation, one panel per quality signal."""
    name = f"aggregate_{task}_hypervolume"
    groups = _by_quality(arms)
    with matplotlib.rc_context(RC):
        fig, axes = _panels(len(groups))
        if not groups:
            empty_axes(axes[0], "no search runs")
            return save_figure(fig, out_dir, name)
        for ax, (signal, members) in zip(axes, groups.items(), strict=True):
            drawn = False
            for arm in members:
                drawn |= _draw_band(
                    ax, arms[arm]["hypervolume_per_generation"], styles[arm], pretty(arm)
                )
            if not drawn:
                empty_axes(ax, "no hypervolume history")
                continue
            ax.set_xlabel("generation")
            ax.set_ylabel("normalized hypervolume (quality \u00d7 LUT)")
            ax.xaxis.get_major_locator().set_params(integer=True)
            ax.set_title(
                f"Hypervolume, {quality_label(signal)} (median, {_band_note(band)})", loc="left"
            )
        _shared_legend(fig, axes)
    return save_figure(fig, out_dir, name)


def _draw_attainment(
    ax: Axes, surfaces: dict[str, list[tuple[float, float]]], style: tuple[str, str], label: str
) -> bool:
    """Median attainment surface as a step line over the band between worst and best."""
    median, best, worst = surfaces["median"], surfaces["best"], surfaces["worst"]
    if not median:
        return False
    color, marker = style
    grid = sorted({x for surface in (median, best, worst) for x, _ in surface})
    ax.fill_between(
        grid,
        [staircase_value(worst, x) for x in grid],
        [staircase_value(best, x) for x in grid],
        step="post",
        color=color,
        alpha=0.16,
        linewidth=0,
    )
    xs = [x for x, _ in median] + [grid[-1]]
    ys = [y for _, y in median] + [median[-1][1]]
    ax.step(
        xs,
        ys,
        where="post",
        color=color,
        marker=marker,
        markevery=max(1, len(xs) // 8),
        markersize=3.2,
        markeredgecolor="white",
        markeredgewidth=0.4,
        label=label,
    )
    return True


def fig_aggregate_attainment(
    task: str,
    arms: dict[str, dict[str, Any]],
    styles: dict[str, tuple[str, str]],
    out_dir: Path,
) -> list[Path]:
    """Empirical attainment surfaces of the final fronts in the LUT/quality plane.

    One panel per quality signal; per arm the median surface (reached by at least half of
    the seeds) over the band between the worst (every seed) and the best (any seed).
    """
    name = f"aggregate_{task}_attainment"
    groups = _by_quality(arms)
    with matplotlib.rc_context(RC):
        fig, axes = _panels(len(groups))
        if not groups:
            empty_axes(axes[0], "no search runs")
            return save_figure(fig, out_dir, name)
        for ax, (signal, members) in zip(axes, groups.items(), strict=True):
            drawn = False
            for arm in members:
                seeds = len(arms[arm]["results"])
                drawn |= _draw_attainment(
                    ax, arms[arm]["attainment"], styles[arm], f"{pretty(arm)} (n={seeds})"
                )
            if not drawn:
                empty_axes(ax, "no feasible candidates")
                continue
            ax.set_xscale("log")
            kind, _, epochs = signal.partition(":")
            if kind == "train":
                ax.set_ylabel(f"val. accuracy after {epochs} epochs")
            else:
                ax.set_yscale("log")
                ax.set_ylabel("parameters" if kind == "params" else f"proxy score ({epochs})")
            ax.set_xlabel("estimated LUTs")
            ax.set_title(f"Attainment of the fronts, {quality_label(signal)}", loc="left")
        _shared_legend(fig, axes)
    return save_figure(fig, out_dir, name)


def _slug(text: str) -> str:
    """File-name part of a stage label (``stage 2 (30 epochs)`` -> ``stage2_30epochs``)."""
    return "".join(c for c in text.replace(" (", "_") if c.isalnum() or c == "_")


def fig_aggregate_outcome(
    task: str,
    label: str,
    stage: dict[str, Any],
    styles: dict[str, tuple[str, str]],
    out_dir: Path,
) -> list[Path]:
    """Attainment of trained accuracy against LUTs per arm for one training stage."""
    name = f"aggregate_{task}_outcome_{_slug(label)}"
    with matplotlib.rc_context(RC):
        fig, ax = figure((SINGLE[0], 2.9))
        drawn = False
        for arm in arm_order(stage["attainment"]):
            seeds = len(stage["arms"].get(arm, {}).get("results", []))
            arm_label = "random feasible" if arm == BASELINE_ARM else pretty(arm)
            drawn |= _draw_attainment(
                ax, stage["attainment"][arm], styles[arm], f"{arm_label} (n={seeds})"
            )
        if not drawn:
            empty_axes(ax, "no trained candidates")
            return save_figure(fig, out_dir, name)
        ax.set_xscale("log")
        ax.set_xlabel("estimated LUTs")
        ax.set_ylabel("best val. accuracy (%)")
        legend_below(fig, ax)
        ax.set_title(f"Trained accuracy per LUT, {label}", loc="left")
    return save_figure(fig, out_dir, name)


# --- tables --------------------------------------------------------------------------------


def search_arms_table(arms: dict[str, dict[str, Any]], sampling: dict[str, Any]) -> str:
    """Per arm: median and range over the seeds of the search metrics and the compute."""
    rows = [
        (
            pretty(arm),
            quality_label(data["quality"]),
            len(data["results"]),
            spread(data["feasibility_rate"], "rate"),
            spread(data["last_generation_rate"], "rate"),
            spread(data["distinct_feasible"]),
            spread(data["front_size"]),
            spread(data["hypervolume"]),
            spread(data["hypervolume_3d"]),
            spread(data["oracle_cpu_hours"]),
            spread(data["train_gpu_hours"]),
        )
        for arm, data in arms.items()
    ]
    if sampling:
        rows.append(
            (
                "random sampling",
                "n/a",
                len(sampling["results"]),
                spread(sampling["feasibility_rate"], "rate"),
                "n/a",
                spread(sampling["distinct_feasible"]),
                "n/a",
                "n/a",
                "n/a",
                spread(sampling["oracle_cpu_hours"]),
                "n/a",
            )
        )
    return markdown_table(
        (
            "arm",
            "quality",
            "seeds",
            "feasibility rate",
            "rate (last gen.)",
            "distinct feasible",
            "front size",
            "HV norm. (quality \u00d7 LUT)",
            "HV norm. (\u00d7 BRAM)",
            "oracle CPU h",
            "train GPU h",
        ),
        rows,
    )


def outcome_arms_table(stage: dict[str, Any], budgets: Sequence[float]) -> str:
    """Per arm: median and range over the seeds of the outcome metrics of one stage."""
    rows = []
    for arm in arm_order(stage["arms"]):
        data = stage["arms"][arm]
        rows.append(
            (
                "random feasible" if arm == BASELINE_ARM else pretty(arm),
                len(data["results"]),
                spread(data.get("n", [])),
                spread(data.get("median_acc", []), "percent"),
                spread(data.get("max_acc", []), "percent"),
                *[spread(data.get(f"best_within_{int(b)}", []), "percent") for b in budgets],
                spread(data.get("hv", [])),
                spread(data.get("hv_log", [])),
                spread(data.get("training_gpu_hours", [])),
            )
        )
    return markdown_table(
        (
            "arm",
            "seeds",
            "n",
            "median acc.",
            "max acc.",
            *[f"best acc. \u2264 {budget_label(b)} LUTs" for b in budgets],
            "HV",
            "HV (log LUT)",
            "post-search train h",
        ),
        rows,
    )


def proxies_table(proxies: dict[str, dict[str, list[float]]]) -> str:
    """Per proxy: median and range over the seeds of its correlation with trained accuracy."""
    names = sorted(proxies, key=lambda k: -abs(statistics.median(proxies[k]["spearman"])))
    return markdown_table(
        ("proxy", "seeds", "n", "Spearman \u03c1", "Kendall \u03c4"),
        [
            (
                pretty(name),
                len(proxies[name]["spearman"]),
                spread(proxies[name]["n"]),
                spread(proxies[name]["spearman"]),
                spread(proxies[name]["kendall"]),
            )
            for name in names
        ],
    )


def task_section(
    task: str,
    results: Sequence[ResultData],
    numbers: dict[str, Any],
    normalization: Normalization,
    options: AggregateOptions,
) -> str:
    """Render the markdown section of one task."""
    seeds = ", ".join(
        f"{r.name}" + (f" (seed {r.seed})" if r.seed is not None else "") for r in results
    )
    text = f"## Task {task}\n\nResults: {seeds}. Cells are median [min, max] over the seeds.\n"
    if numbers["arms"] or numbers["sampling"]:
        text += "\n### Search\n\n" + search_arms_table(numbers["arms"], numbers["sampling"])
        text += (
            "\nHypervolumes are computed on normalized objectives with the reference point at "
            "the nadir (1 = the whole box); they compare arms of the same quality signal. "
            f"{normalization.describe()}. The median attainment surface of n seeds is the one "
            f"reached by at least {median_level(max(1, len(results)))} of them.\n"
        )
    outcome = numbers["outcome"]
    for label, stage in outcome.get("stages", {}).items():
        text += f"\n### Outcome after training, {label}\n\n"
        text += outcome_arms_table(stage, options.budgets)
    if outcome:
        model = f"`{options.cost_model}`" if options.cost_model else "each candidate's own"
        text += (
            f"\nLUT estimates: {model} cost model. Hypervolume reference: 0 % accuracy at "
            f"{fmt(outcome['reference_lut'])} LUTs ({outcome['reference_source']}); HV (log LUT) "
            f"starts at {fmt(options.floor_lut)} LUTs.\n"
        )
    if numbers["proxies"]:
        text += "\n### Proxy correlation with trained accuracy\n\n"
        text += proxies_table(numbers["proxies"])
    return text


def render_aggregate(
    results: Sequence[tuple[str, str | Path]] | Sequence[ResultData],
    out_dir: str | Path,
    options: AggregateOptions | None = None,
    progress: Callable[[str], None] | None = None,
) -> list[Path]:
    """Render the cross-seed report of ``results`` ((name, directory) pairs) into ``out_dir``.

    Per task: ``aggregate_<task>_feasibility_per_generation``, ``_cumulative_feasible``,
    ``_hypervolume``, ``_attainment`` and one ``_outcome_<stage>`` per training stage (PDF and
    PNG). For all tasks: ``aggregate_summary.md`` (the tables), ``aggregate_summary.json``
    (every number behind the tables and curves) and ``normalization.json`` (the bounds per
    task, reusable by ``finn nas report --normalization``).
    """
    options = options or AggregateOptions()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    say = progress or (lambda _msg: None)
    loaded: list[ResultData] = []
    for item in results:
        if isinstance(item, ResultData):
            loaded.append(item)
        else:
            say(f"loading {item[0]} from {item[1]}")
            loaded.append(load_result(item[0], item[1]))
    tasks: dict[str, list[ResultData]] = {}
    for result in loaded:
        tasks.setdefault(result.task, []).append(result)
    paths: list[Path] = []
    sections = []
    numbers: dict[str, Any] = {}
    normalizations: dict[str, Any] = {}
    for task, members in sorted(tasks.items()):
        say(f"task {task}: {len(members)} results")
        arms, normalization = aggregate_search(members, options)
        task_numbers = {
            "results": [
                {"name": r.name, "directory": str(r.directory), "seed": r.seed} for r in members
            ],
            "arms": arms,
            "sampling": aggregate_sampling(members, options.band),
            "outcome": aggregate_outcome(members, options),
            "proxies": aggregate_proxies(members),
        }
        outcome_arms = [
            a for s in task_numbers["outcome"].get("stages", {}).values() for a in s["arms"]
        ]
        styles = arm_styles(arm_order([*arms, *outcome_arms]))
        sampling = task_numbers["sampling"]
        paths += fig_aggregate_feasibility(task, arms, sampling, styles, out_dir, options.band)
        paths += fig_aggregate_cumulative(task, arms, sampling, styles, out_dir, options.band)
        paths += fig_aggregate_hypervolume(task, arms, styles, out_dir, options.band)
        paths += fig_aggregate_attainment(task, arms, styles, out_dir)
        for label, stage in task_numbers["outcome"].get("stages", {}).items():
            paths += fig_aggregate_outcome(task, label, stage, styles, out_dir)
        sections.append(task_section(task, members, task_numbers, normalization, options))
        numbers[task] = task_numbers
        normalizations[task] = normalization.to_dict()
    table = out_dir / "aggregate_summary.md"
    table.write_text("# NAS aggregate report\n\n" + "\n".join(sections))
    summary = out_dir / "aggregate_summary.json"
    summary.write_text(json.dumps(json_safe(numbers), indent=2))
    bounds = out_dir / NORMALIZATION_FILE
    bounds.write_text(json.dumps(normalizations, indent=2))
    return [*paths, table, summary, bounds]
