"""Outcome of the search arms after training (the output of ``finn nas train-fronts``).

Generalizes the two-series outcome comparison of :mod:`finn.nas.experiments.report_search`
(one front against random feasible candidates) to any number of arms and training stages:
per stage and arm the trained accuracies, the best accuracy within LUT budgets, the
accuracy-vs-LUT hypervolume against a fixed reference, the upper envelopes in one plot, and
next to them what each arm spent (oracle CPU hours and in-loop training GPU hours of the
search, GPU hours of the post-search training), so that arms are compared as accuracy gained
per compute spent. The cost axis can be re-read under another cost model.
"""

from __future__ import annotations

import json
import math
import matplotlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from finn.nas.experiments.report import (
    DOUBLE,
    RC,
    SamplingData,
    _median,
    figure,
    finite,
    fmt,
    json_safe,
    legend_below,
    load_sampling,
    markdown_table,
    percent,
    pretty,
    read_json,
    read_jsonl,
    save_figure,
)
from finn.nas.experiments.report_search import (
    BASELINE_ARM,
    OutcomeSeries,
    SearchData,
    accuracy_lut_hypervolume,
    arm_styles,
    envelope_at,
    load_search,
    plot_outcome_panel,
    recorded_budget,
    search_costs,
    upper_envelope,
    variant_name,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

#: LUT budgets at which the envelope accuracy is tabulated (suits CIFAR-10 and RadioML).
LUT_BUDGETS = (1000, 2000, 5000, 10000, 20000, 50000)
#: Lower end of the LUT axis of the log-scaled hypervolume: cheaper candidates count as this.
FLOOR_LUT = 100.0
STAGE_KEYS = ("1", "2", "3")
#: Stage key of two ``finn nas groundtruth`` directories read as one training stage.
LEGACY_STAGE = "groundtruth"


@dataclass
class StageData:
    """The training rows of one stage (the latest row per genotype)."""

    key: str
    epochs: int
    rows: list[dict[str, Any]]

    @property
    def label(self) -> str:
        """Heading of the stage: ``stage 2 (30 epochs)``."""
        name = f"stage {self.key}" if self.key in STAGE_KEYS else self.key
        return f"{name} ({self.epochs} epoch{'' if self.epochs == 1 else 's'})"

    @property
    def usable(self) -> list[dict[str, Any]]:
        """Rows whose training finished without error."""
        return [r for r in self.rows if r.get("train", {}).get("error") is None]


@dataclass
class FrontTrainingData:
    """A ``finn nas train-fronts`` output: its stages and the arm membership of the candidates."""

    directory: Path
    config: dict[str, Any]
    stages: list[StageData]
    #: hash -> arms, from ``candidates.jsonl`` (the rows' own ``arms`` when a hash is missing).
    membership: dict[str, list[str]] = field(default_factory=dict)

    def arms_of(self, row: dict[str, Any]) -> list[str]:
        """Arms the candidate of ``row`` belongs to."""
        return self.membership.get(row.get("hash", ""), row.get("arms") or [])

    @property
    def arms(self) -> list[str]:
        """All arms in order of first appearance, the baseline last."""
        names = list(dict.fromkeys(a for s in self.stages for r in s.rows for a in self.arms_of(r)))
        return [n for n in names if n != BASELINE_ARM] + [n for n in names if n == BASELINE_ARM]

    @property
    def resource_budget(self) -> dict[str, float]:
        """Resource budget of the trained runs as recorded by the driver (``{}`` if none)."""
        return dict(self.config.get("resource_budget") or {})


def _stage_epochs(rows: Sequence[dict[str, Any]], fallback: int = 0) -> int:
    """Epochs of a stage: the most common configured epoch count of its trained rows."""
    counts: dict[int, int] = {}
    for row in rows:
        epochs = row.get("epochs") or row.get("train", {}).get("epochs_run")
        if finite(epochs) and row.get("reused") is None:
            counts[int(epochs)] = counts.get(int(epochs), 0) + 1
    return max(counts, key=lambda e: (counts[e], e)) if counts else fallback


def is_front_training(directory: str | Path) -> bool:
    """Tell whether ``directory`` is a ``finn nas train-fronts`` output."""
    directory = Path(directory)
    config = read_json(directory / "config.json") if directory.is_dir() else None
    return bool(config) and "front_training" in config


def load_front_training(directory: str | Path) -> FrontTrainingData:
    """Load the stages of a ``finn nas train-fronts`` output (running outputs included)."""
    directory = Path(directory)
    config = read_json(directory / "config.json") or {}
    protocol = config.get("front_training") or {}
    configured = {
        "1": protocol.get("epochs_all", 0),
        "2": protocol.get("epochs_top", 0),
        "3": protocol.get("epochs_final", 0),
    }
    stages = []
    for key in STAGE_KEYS:
        latest = {
            row["hash"]: row
            for row in read_jsonl(directory / f"stage{key}" / "training.jsonl")
            if "hash" in row
        }
        if latest:
            rows = list(latest.values())
            stages.append(StageData(key, int(configured[key] or _stage_epochs(rows)), rows))
    membership = {
        row["hash"]: list(row.get("arms") or [])
        for row in read_jsonl(directory / "candidates.jsonl")
        if "hash" in row
    }
    return FrontTrainingData(directory, config, stages, membership)


def legacy_front_training(
    random_dir: str | Path | None, front_dir: str | Path | None, arm: str | None = None
) -> FrontTrainingData:
    """Read two ``finn nas groundtruth`` directories as one stage of a front training.

    ``random_dir`` holds the trained random feasible candidates (the baseline arm),
    ``front_dir`` the trained front of one search arm. The arm is named ``arm``, else after
    the exported run the front directory was trained from, else ``front``.
    """
    rows: dict[str, dict[str, Any]] = {}
    epochs = 0
    directory = Path(front_dir or random_dir or ".")
    for source, name in ((front_dir, arm), (random_dir, BASELINE_ARM)):
        if source is None:
            continue
        source = Path(source)
        config = read_json(source / "config.json") or {}
        if name is None:
            parent = Path(str(config.get("records") or "")).parent.name
            name = variant_name(Path(parent)) if parent and parent != "sampling" else "front"
        epochs = epochs or int(((config.get("config") or {}).get("train") or {}).get("epochs") or 0)
        for row in read_jsonl(source / "training.jsonl"):
            if "hash" not in row:
                continue
            known = rows.setdefault(row["hash"], {**row, "arms": []})
            if name not in known["arms"]:
                known["arms"].append(name)
    stage = StageData(
        LEGACY_STAGE, epochs or _stage_epochs(list(rows.values())), list(rows.values())
    )
    return FrontTrainingData(directory, {}, [stage] if rows else [])


# --- cost axis -----------------------------------------------------------------------------


def rescored_totals(directory: str | Path) -> dict[str, dict[str, dict[str, float]]]:
    """Total estimates written by ``finn nas rescore``: ``{cost model: {hash: totals}}``.

    Reads every ``rescored_<cost model>.jsonl`` of ``directory`` (one row per candidate with
    ``hash`` and ``total``; everything else in the rows is skipped). Missing directory: ``{}``.
    """
    directory = Path(directory)
    result: dict[str, dict[str, dict[str, float]]] = {}
    if not directory.is_dir():
        return result
    for path in sorted(directory.glob("rescored_*.jsonl")):
        totals: dict[str, dict[str, float]] = {}
        rows = read_jsonl(path, transform=lambda row: {k: row.get(k) for k in ("hash", "total")})
        for row in rows:
            if row["hash"] and isinstance(row["total"], dict):
                totals.setdefault(row["hash"], row["total"])
        result[path.stem[len("rescored_") :]] = totals
    return result


def apply_rescored(
    runs: Iterable[SearchData | SamplingData], rescored: dict[str, dict[str, dict[str, float]]]
) -> None:
    """Add re-scored totals to the records of ``runs`` as further cost models (in place).

    An estimate a record already carries under the same name is kept.
    """
    if not rescored:
        return
    for run in runs:
        for record in run.records:
            for model, totals in rescored.items():
                if record.hash in totals and not (record.result.estimates.get(model) or {}).get(
                    "total"
                ):
                    record.result.estimates[model] = {"total": totals[record.hash]}


def estimate_lookup(
    runs: Iterable[SearchData | SamplingData], cost_model: str
) -> dict[str, dict[str, float]]:
    """Map hash -> total estimates of ``cost_model`` from the records of ``runs`` (if present)."""
    lookup: dict[str, dict[str, float]] = {}
    for run in runs:
        for record in run.records:
            total = (record.result.estimates.get(cost_model) or {}).get("total")
            if total:
                lookup.setdefault(record.hash, total)
    return lookup


def row_resources(
    row: dict[str, Any],
    cost_model: str | None = None,
    lookup: dict[str, dict[str, float]] | None = None,
) -> tuple[dict[str, float], bool]:
    """Resource totals of a training row and whether they are of the requested cost model.

    Without ``cost_model`` these are the row's own estimates (the cost model its run
    optimized). With one, the totals come from ``lookup`` (the run records, which a later
    re-scoring may have extended) or from the row's ``estimates_by_model``; a row without
    them keeps its own estimates and is reported as not converted.
    """
    if cost_model:
        total = (lookup or {}).get(row.get("hash", ""))
        total = total or (row.get("estimates_by_model") or {}).get(cost_model)
        if total:
            return total, True
        return row.get("estimates") or {}, row.get("cost_model") == cost_model
    return row.get("estimates") or {}, True


def stage_series(
    data: FrontTrainingData,
    stage: StageData,
    cost_model: str | None = None,
    lookup: dict[str, dict[str, float]] | None = None,
) -> tuple[list[OutcomeSeries], int]:
    """One outcome series (LUT, fps, accuracy %) per arm of ``stage``.

    Also returns the number of candidates that have no estimate of ``cost_model`` and are
    drawn at their own.
    """
    points: dict[str, list[tuple[float, float, float]]] = {arm: [] for arm in data.arms}
    missing = 0
    for row in stage.usable:
        resources, converted = row_resources(row, cost_model, lookup)
        lut = resources.get("LUT")
        accuracy = row.get("train", {}).get("best_val_acc")
        fps = row.get("est_fps")
        if not (finite(lut) and lut > 0 and finite(accuracy)):
            continue
        missing += int(not converted)
        point = (float(lut), float(fps) if finite(fps) and fps > 0 else math.nan, 100 * accuracy)
        for arm in data.arms_of(row):
            points.setdefault(arm, []).append(point)
    series = [
        OutcomeSeries(
            arm,
            "random feasible" if arm == BASELINE_ARM else pretty(arm),
            data.directory,
            points[arm],
        )
        for arm in points
    ]
    return series, missing


def budget_label(budget: float) -> str:
    """Short label of a LUT budget: ``1k``, ``2.5k``, ``500``."""
    return f"{budget / 1000:g}k" if budget >= 1000 else f"{budget:g}"


def outcome_metrics(
    points: Sequence[tuple[float, float]],
    budgets: Sequence[float] = LUT_BUDGETS,
    reference_lut: float = 0.0,
    floor_lut: float = FLOOR_LUT,
) -> dict[str, Any]:
    """Outcome numbers of one arm from its (LUTs, accuracy %) points.

    ``hv``: area under the accuracy-vs-LUT envelope up to ``reference_lut``, as a share of
    100 % x reference LUTs. ``hv_log``: the same on a log10 LUT axis between ``floor_lut`` and
    the reference, which weighs every decade of cost equally instead of the largest networks.
    Candidates above the reference contribute nothing.
    """
    points = list(points)
    envelope = upper_envelope(points, "low")
    metrics: dict[str, Any] = {
        "n": len(points),
        "median_acc": _median([y for _, y in points]) if points else math.nan,
        "max_acc": max((y for _, y in points), default=math.nan),
        "median_lut": _median([x for x, _ in points]) if points else math.nan,
        "best_within": {str(int(b)): envelope_at(envelope, b) for b in budgets},
        "hv": math.nan,
        "hv_log": math.nan,
    }
    if points and reference_lut > 0:
        metrics["hv"] = accuracy_lut_hypervolume(points, reference_lut) / (100.0 * reference_lut)
        span = math.log10(reference_lut) - math.log10(floor_lut)
        if span > 0:
            logged = [(math.log10(max(x, floor_lut)), y) for x, y in points]
            metrics["hv_log"] = accuracy_lut_hypervolume(logged, math.log10(reference_lut)) / (
                100.0 * span
            )
    return metrics


def resolve_reference_lut(
    explicit: float | None,
    budget: dict[str, float] | None,
    luts: Iterable[float],
) -> tuple[float, str]:
    """Return the reference LUT count of the hypervolume and where it comes from.

    An explicit value, else the LUT budget recorded in the run configurations, else the
    largest candidate of all series.
    """
    if explicit:
        return float(explicit), "given explicitly"
    if budget and budget.get("LUT"):
        return float(budget["LUT"]), "the LUT budget of the runs"
    return max(luts, default=0.0), "the largest candidate of all series"


def training_hours(data: FrontTrainingData, arm: str, upto: str) -> float:
    """Hours of post-search training spent on the candidates of ``arm`` up to stage ``upto``.

    A candidate shared by several arms counts for each of them (every arm alone would have
    had to train it); results taken over from the in-loop training of a search cost nothing
    here, they are part of the search's own training time.
    """
    seconds = 0.0
    for stage in data.stages:
        seconds += sum(
            float(row.get("gpu_seconds") or row.get("train", {}).get("seconds") or 0.0)
            for row in stage.rows
            if arm in data.arms_of(row) and row.get("reused") is None
        )
        if stage.key == upto:
            break
    return seconds / 3600.0


def arm_costs(
    arm: str, searches: dict[str, SearchData], sampling: SamplingData | None = None
) -> dict[str, float]:
    """Compute a search arm spent before the post-search training (NaN when unknown).

    For the baseline arm the oracle hours are those of the sampling run.
    """
    if arm in searches:
        return search_costs(searches[arm])
    if arm == BASELINE_ARM and sampling is not None:
        return {
            "oracle_cpu_hours": sum(r.seconds for r in sampling.records) / 3600.0,
            "train_gpu_hours": 0.0,
        }
    return {"oracle_cpu_hours": math.nan, "train_gpu_hours": math.nan}


def outcome_by_stage(
    data: FrontTrainingData,
    budgets: Sequence[float] = LUT_BUDGETS,
    reference_lut: float | None = None,
    floor_lut: float = FLOOR_LUT,
    cost_model: str | None = None,
    lookup: dict[str, dict[str, float]] | None = None,
    budget: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Outcome metrics of every stage and arm of a front training.

    Returns ``{"reference_lut", "reference_source", "unconverted", "stages": {stage key:
    {"label", "epochs", "arms": {arm: metrics}}}}``; the reference is shared by all stages
    (see :func:`resolve_reference_lut`, ``budget`` defaults to the one the driver recorded).
    """
    series = {stage.key: stage_series(data, stage, cost_model, lookup) for stage in data.stages}
    reference, source = resolve_reference_lut(
        reference_lut,
        budget if budget is not None else data.resource_budget,
        (lut for per_stage, _ in series.values() for s in per_stage for lut in s.luts),
    )
    result: dict[str, Any] = {
        "reference_lut": reference,
        "reference_source": source,
        "floor_lut": floor_lut,
        "cost_model": cost_model,
        "unconverted": max((missing for _, missing in series.values()), default=0),
        "stages": {},
    }
    for stage in data.stages:
        arms = {}
        for s in series[stage.key][0]:
            metrics = outcome_metrics(
                [(p[0], p[2]) for p in s.points], budgets, reference, floor_lut
            )
            metrics["training_gpu_hours"] = training_hours(data, s.name, stage.key)
            arms[s.name] = metrics
        result["stages"][stage.key] = {"label": stage.label, "epochs": stage.epochs, "arms": arms}
    return result


# --- rendering -----------------------------------------------------------------------------


def fig_fronts_outcome(
    series: Sequence[OutcomeSeries], stage: StageData, out_dir: Path, cost_model: str | None
) -> list[Path]:
    """Trained accuracy vs. LUTs and vs. fps of every arm of one stage, with upper envelopes."""
    styles = arm_styles([s.name for s in series])
    with matplotlib.rc_context(RC):
        fig, (ax_lut, ax_fps) = figure((DOUBLE[0], 3.0), ncols=2)
        drawn = plot_outcome_panel(ax_lut, series, "lut", styles)
        plot_outcome_panel(ax_fps, series, "fps", styles)
        if drawn and cost_model:
            ax_lut.set_xlabel(f"estimated LUTs ({cost_model})")
        ax_lut.set_title(f"Accuracy per LUT, {stage.label}", loc="left")
        ax_fps.set_title("Accuracy per throughput", loc="left")
        if drawn:
            legend_below(fig, ax_lut, ncols=4)
    return save_figure(fig, out_dir, f"fronts_outcome_stage{stage.key}")


def fronts_table(
    data: FrontTrainingData,
    outcome: dict[str, Any],
    costs: dict[str, dict[str, float]],
    budgets: Sequence[float] = LUT_BUDGETS,
) -> str:
    """Markdown tables of the outcome per stage and arm, with the compute spent per arm."""
    text = f"## Outcome per arm: {data.directory.name}\n"
    for stage in outcome["stages"].values():
        rows = []
        for arm, m in stage["arms"].items():
            cost = costs.get(arm, {})
            has = m["n"] > 0
            rows.append(
                (
                    "random feasible" if arm == BASELINE_ARM else pretty(arm),
                    m["n"],
                    percent(m["median_acc"], 100) if has else "n/a",
                    percent(m["max_acc"], 100) if has else "n/a",
                    fmt(m["median_lut"]) if has else "n/a",
                    *[
                        percent(m["best_within"][str(int(b))], 100)
                        if finite(m["best_within"][str(int(b))])
                        else "n/a"
                        for b in budgets
                    ],
                    fmt(m["hv"], 3),
                    fmt(m["hv_log"], 3),
                    fmt(cost.get("oracle_cpu_hours"), 3),
                    fmt(cost.get("train_gpu_hours"), 3),
                    fmt(m["training_gpu_hours"], 3),
                )
            )
        text += f"\n### {stage['label'][0].upper()}{stage['label'][1:]}\n\n" + markdown_table(
            (
                "arm",
                "n",
                "median acc.",
                "max acc.",
                "median LUTs",
                *[f"best acc. \u2264 {budget_label(b)} LUTs" for b in budgets],
                "HV",
                "HV (log LUT)",
                "search: oracle CPU h",
                "search: train GPU h",
                "post-search train h",
            ),
            rows,
        )
    model = (
        f"the cost model `{outcome['cost_model']}`"
        if outcome["cost_model"]
        else "each candidate's own cost model"
    )
    text += (
        f"\nLUTs are the estimates of {model}"
        + (
            f" ({outcome['unconverted']} candidates have no such estimate and keep their own)"
            if outcome["unconverted"]
            else ""
        )
        + f". Hypervolume reference: 0 % accuracy at {fmt(outcome['reference_lut'])} LUTs "
        f"({outcome['reference_source']}); HV is the area under the accuracy-vs-LUT envelope as "
        "a share of 100 % \u00d7 reference LUTs, HV (log LUT) the same on a log10 LUT axis from "
        f"{fmt(outcome['floor_lut'])} LUTs. Post-search training hours are cumulative over the "
        "stages; a candidate shared by several arms counts for each, results taken over from a "
        "search's in-loop training count as that search's training time.\n"
    )
    return text


def _load_searches(
    data: FrontTrainingData, search: Sequence[str | Path | SearchData]
) -> dict[str, SearchData]:
    """Load the search runs behind the arms: the given ones, else those the driver recorded."""
    sources: list[Any] = list(search)
    names: dict[str, str] = {}
    if not sources:
        for run in data.config.get("runs", []):
            directory = Path(run.get("directory", ""))
            if run.get("kind") == "search" and (directory / "records.jsonl").exists():
                sources.append(directory)
                names[str(directory)] = run.get("name", "")
    searches: dict[str, SearchData] = {}
    for source in sources:
        run = source if isinstance(source, SearchData) else load_search(source, slim=True)
        searches[names.get(str(run.directory)) or run.name] = run
    return searches


def render_fronts(
    directory: str | Path,
    out_dir: str | Path,
    search: Sequence[str | Path | SearchData] = (),
    sampling: str | Path | SamplingData | None = None,
    budgets: Sequence[float] = LUT_BUDGETS,
    reference_lut: float | None = None,
    cost_model: str | None = None,
    floor_lut: float = FLOOR_LUT,
    rescore: str | Path | None = None,
) -> list[Path]:
    """Render the outcome comparison of a ``finn nas train-fronts`` output into ``out_dir``.

    ``search`` are the search runs of the arms (directories or loaded runs; by default those
    recorded by the driver, where they still exist) and ``sampling`` the sampling run of the
    baseline: they provide the compute spent per arm, the resource budget and, with
    ``cost_model``, the estimates of that model; ``rescore`` is a ``finn nas rescore`` output
    with further cost models. Writes ``fronts_outcome_stage<k>`` per stage,
    ``fronts_outcome_summary.md`` and ``fronts_outcome.json``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_front_training(directory)
    searches = _load_searches(data, search)
    if sampling is not None and not isinstance(sampling, SamplingData):
        sampling = load_sampling(sampling, slim=True)
    runs: list[SearchData | SamplingData] = list(searches.values())
    if sampling is not None:
        runs.append(sampling)
    lookup = None
    if cost_model:
        lookup = estimate_lookup(runs, cost_model)
        if rescore is not None:
            lookup = {**rescored_totals(rescore).get(cost_model, {}), **lookup}
    budget = data.resource_budget or recorded_budget(list(searches.values()))
    outcome = outcome_by_stage(
        data, budgets, reference_lut, floor_lut, cost_model, lookup, budget=budget
    )
    costs = {arm: arm_costs(arm, searches, sampling) for arm in data.arms}
    paths: list[Path] = []
    for stage in data.stages:
        series, _ = stage_series(data, stage, cost_model, lookup)
        paths += fig_fronts_outcome(series, stage, out_dir, cost_model)
    table = out_dir / "fronts_outcome_summary.md"
    table.write_text(fronts_table(data, outcome, costs, budgets))
    numbers = out_dir / "fronts_outcome.json"
    numbers.write_text(json.dumps(json_safe({**outcome, "costs": costs}), indent=2))
    return [*paths, table, numbers]
