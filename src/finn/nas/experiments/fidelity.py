"""Fidelity of the cost models against synthesized candidates (``finn nas fidelity``).

``finn nas export`` writes the candidates of a run as QONNX models with a ``finn bench``
config; the bench run builds each of them through out-of-context synthesis. This module joins
the reports of those builds with the exported records and tells, for every cost model the
records carry (the analytical one, the recorded empirical sets) and for any re-scored
estimates (``finn nas rescore``), how close the estimates are to the synthesized design.

Expected layout of the results directory (what ``finn bench`` writes; ``ci/collect`` and
``ci/qor/end2end_*.py`` read the same files)::

    <results>/[build_artifacts/]runs_output/run_<id>/reports/
        metadata_bench.json           params.model_path (-> <hash16>.onnx) and the run status
        metadata_builder.json         status of the build itself
        ooc_synth_and_timing.json     totals of the placed and routed stitched IP, WNS, fmax
        post_synth_resources_dcp.json per-instance resources of the synthesized stitched IP
                                      (written with stitched_ip_gen_dcp; device level on top)
        post_synth_resources.json     per-instance resources of a bitfile build (with shell)
        rtlsim_performance.json       simulated interval and throughput per output stream
        estimate_layer_resources.json the build's own analytical estimate

A design is matched to its candidate through the model file name. The stitched IP contains
FIFOs and data width converters, which the oracle does not estimate (they are inserted after
its flow): with per-instance numbers the estimates are also compared against the sum of the
other instances (``layers``) and per operator category; the out-of-context totals include
everything.
"""

from __future__ import annotations

import csv
import json
import math
import matplotlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from finn.nas.cost import ANALYTICAL
from finn.nas.experiments.report import (
    DOUBLE,
    INK_SECONDARY,
    MARKERS,
    MUTED,
    RC,
    SERIES,
    assign_colors,
    empty_axes,
    figure,
    save_figure,
)
from finn.nas.experiments.rescore import RESCORED_SUFFIX, read_rescored, totals
from finn.nas.experiments.sampling import RECORDS_FILE, read_records

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from finn.nas.evaluate import CandidateEvaluation

EXPORT_SUMMARY_FILE = "export_summary.json"
FIDELITY_FILE = "fidelity"
CANDIDATES_FILE = "candidates.csv"
#: Resources compared with the synthesized design (BRAM in 18K-block equivalents).
RESOURCES = ("LUT", "BRAM_18K", "DSP", "URAM")
#: Name of the build's own analytical estimate (on the re-exported weights) as a cost model.
BUILD_ESTIMATE = "analytical@build"
#: Operator category -> substrings of the node names it collects, first match wins (the
#: categories of ``finn.qor.evaluation.OPTYPE_CATEGORIES`` plus the pooling/padding layers).
CATEGORIES: dict[str, tuple[str, ...]] = {
    "MVAU": ("MVAU",),
    "VVAU": ("VVAU",),
    "SWG": ("ConvolutionInputGenerator",),
    "Thresholding": ("Thresholding",),
    "Eltwise": ("Elementwise",),
    "Pool": ("Pool",),
    "FMPadding": ("FMPadding",),
    "FIFO": ("StreamingFIFO",),
    "DWC": ("DataWidthConverter",),
    "TLastMarker": ("TLastMarker",),
}
OTHER = "Other"
#: Categories the oracle's graph does not contain (inserted later in the build; the bench
#: flow adds a TLastMarker for its instrumentation).
INSERTED = frozenset({"FIFO", "DWC", "TLastMarker"})
#: Instances of a per-instance report that are not layers of the dataflow graph.
NOT_LAYERS = frozenset(
    {"(top)", "top_instrumentation_wrap_0_0", "top_axi_interconnect_0_0", "top_smartconnect_0_0"}
)


def category_of(node: str) -> str:
    """Operator category of a node or instance name."""
    for category, patterns in CATEGORIES.items():
        if any(pattern in node for pattern in patterns):
            return category
    return OTHER


def normalize(resources: dict[str, Any]) -> dict[str, float]:
    """Map a resource report entry onto :data:`RESOURCES`.

    BRAM counts in 18K-block equivalents (a 36K block is two), the DSP primitive variants are
    merged; other keys (FF, SRL, ...) are dropped.
    """
    result: dict[str, float] = {}
    for key, value in resources.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        if key == "BRAM_36K":
            result["BRAM_18K"] = result.get("BRAM_18K", 0.0) + 2.0 * value
        elif key in ("DSP48E", "DSP58E", "DSP58E1", "DSP58E2"):
            result["DSP"] = result.get("DSP", 0.0) + float(value)
        elif key in RESOURCES:
            result[key] = result.get(key, 0.0) + float(value)
    return result


def by_category(per_node: dict[str, dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Sum a per-node (or per-instance) resource report per operator category."""
    table: dict[str, dict[str, float]] = {}
    for node, resources in per_node.items():
        if node in NOT_LAYERS or node == "total" or not isinstance(resources, dict):
            continue
        row = table.setdefault(category_of(node), {})
        for resource, value in normalize(resources).items():
            row[resource] = row.get(resource, 0.0) + value
    return table


# --- loading ----------------------------------------------------------------------------------


def _read_json(path: Path) -> Any:
    """Read a JSON file; ``None`` if it is missing or does not parse (a build cut short)."""
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except ValueError:
        return None


@dataclass
class Build:
    """What one bench run left behind for one candidate."""

    run_id: int
    model: str
    #: ``ok``, ``failed`` or ``skipped`` (bench and builder status combined).
    status: str
    ooc: dict[str, Any] | None = None
    #: Per-instance resources of the synthesized design and the report they come from.
    instances: dict[str, dict[str, Any]] | None = None
    instances_source: str | None = None
    rtlsim: list[dict[str, Any]] = field(default_factory=list)
    build_estimate: dict[str, dict[str, Any]] | None = None

    @property
    def synthesized(self) -> bool:
        """Whether the build produced synthesis results."""
        return self.ooc is not None or self.instances is not None

    def total(self) -> dict[str, float] | None:
        """Resources of the whole synthesized stitched IP, ``None`` without such a number.

        The out-of-context report if present, otherwise the top level of the stitched IP's
        own synthesis; the top level of a bitfile build includes the shell and is not used.
        """
        if self.ooc is not None:
            total = normalize(self.ooc)
            if not {"BRAM_18K", "BRAM_36K"} & set(self.ooc) and "BRAM" in self.ooc:
                total["BRAM_18K"] = 2.0 * float(self.ooc["BRAM"])  # 36K tiles
            return total
        if self.instances is not None and self.instances_source == "post_synth_resources_dcp":
            top = self.instances.get("(top)")
            if isinstance(top, dict):
                return normalize(top)
        return None

    def categories(self) -> dict[str, dict[str, float]] | None:
        """Synthesized resources per operator category, ``None`` without instance numbers."""
        return by_category(self.instances) if self.instances is not None else None

    def layers(self) -> dict[str, float] | None:
        """Synthesized resources of the layers the oracle estimates (no FIFOs, no DWCs)."""
        categories = self.categories()
        if categories is None:
            return None
        total = dict.fromkeys(RESOURCES, 0.0)
        for category, row in categories.items():
            if category in INSERTED:
                continue
            for resource, value in row.items():
                total[resource] += value
        return total

    def simulated(self) -> dict[str, float] | None:
        """Interval (cycles per frame) and throughput of the slowest simulated output stream."""
        streams = [
            s
            for s in self.rtlsim
            if isinstance(s, dict) and s.get("intervals") and s.get("throughput_fps")
        ]
        if not streams:
            return None
        slowest = min(streams, key=lambda s: float(s["throughput_fps"]))
        return {
            "interval_cycles": float(slowest["intervals"][0]),
            "throughput_fps": float(slowest["throughput_fps"]),
        }


def runs_output_dir(results_dir: Path) -> Path:
    """Locate the ``runs_output`` tree of a bench run below ``results_dir``."""
    for candidate in (
        results_dir / "runs_output",
        results_dir / "build_artifacts" / "runs_output",
        results_dir,
    ):
        if candidate.is_dir() and any(candidate.glob("run_*")):
            return candidate
    raise ValueError(
        f"no bench runs found in {results_dir} (expected runs_output/run_<id>/reports/, directly "
        "or below build_artifacts/)"
    )


def _instances(reports: Path) -> tuple[dict[str, dict[str, Any]] | None, str | None]:
    """Read the per-instance resource report of a build, the stitched IP's own one first."""
    for name in ("post_synth_resources_dcp", "post_synth_resources"):
        report = _read_json(reports / f"{name}.json")
        if not isinstance(report, dict) or not report:
            continue
        # the analysis pass reports per device; a single-device report may keep that level
        if all(str(key).isdigit() and isinstance(value, dict) for key, value in report.items()):
            merged: dict[str, dict[str, Any]] = {}
            for device in report.values():
                merged.update(device)
            report = merged
        return report, name
    return None, None


def read_build(run_dir: Path) -> Build | None:
    """Read the reports of one ``run_<id>`` directory, ``None`` if it has no metadata."""
    reports = run_dir / "reports"
    metadata = _read_json(reports / "metadata_bench.json")
    if not isinstance(metadata, dict):
        return None
    model = Path(str(metadata.get("params", {}).get("model_path", ""))).name
    status = str(metadata.get("status", "failed"))
    builder = _read_json(reports / "metadata_builder.json")
    if isinstance(builder, dict) and builder.get("status") == "failed":
        status = "failed"
    try:
        run_id = int(run_dir.name.removeprefix("run_"))
    except ValueError:
        run_id = -1
    build = Build(run_id=run_id, model=model, status=status)
    ooc = _read_json(reports / "ooc_synth_and_timing.json")
    build.ooc = ooc if isinstance(ooc, dict) and "LUT" in ooc else None
    build.instances, build.instances_source = _instances(reports)
    rtlsim = _read_json(reports / "rtlsim_performance.json")
    build.rtlsim = rtlsim if isinstance(rtlsim, list) else []
    estimate = _read_json(reports / "estimate_layer_resources.json")
    build.build_estimate = estimate if isinstance(estimate, dict) else None
    return build


def read_builds(results_dir: str | Path) -> dict[str, Build]:
    """Read all bench runs below ``results_dir``, keyed by model file name.

    Of several runs of the same model (a retried job) the one with synthesis results wins,
    then the later one.
    """
    builds: dict[str, Build] = {}
    directory = runs_output_dir(Path(results_dir))
    for run_dir in sorted(directory.glob("run_*")):
        build = read_build(run_dir)
        if build is None or not build.model:
            continue
        known = builds.get(build.model)
        if known is None or (build.synthesized, build.run_id) >= (known.synthesized, known.run_id):
            builds[build.model] = build
    return builds


# --- joining ----------------------------------------------------------------------------------


@dataclass
class Joined:
    """An exported candidate with its estimates per cost model and its build, if any."""

    record: CandidateEvaluation
    model: str
    #: ``{cost model: {"total": ..., "per_node": ...}}``.
    estimates: dict[str, dict[str, Any]]
    build: Build | None


def recorded_estimates(record: CandidateEvaluation) -> dict[str, dict[str, Any]]:
    """Return the estimates a record carries, per cost model (old records: the single one)."""
    estimates = {
        name: {"total": entry["total"], "per_node": entry["per_node"]}
        for name, entry in record.result.estimates.items()
        if isinstance(entry.get("total"), dict) and isinstance(entry.get("per_node"), dict)
    }
    if not estimates and record.result.resources_total:
        estimates[record.result.cost_model or ANALYTICAL] = {
            "total": record.result.resources_total,
            "per_node": record.result.resources_per_node,
        }
    return estimates


def join(
    records: Sequence[CandidateEvaluation],
    builds: dict[str, Build],
    rescored: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> list[Joined]:
    """Attach to every record its build (by ``<hash16>.onnx``) and all its estimates.

    ``rescored`` maps a cost model name to ``{hash: row}`` of a re-scoring; a name the
    records already use gets the re-scoring suffix. The build's own analytical estimate is
    added as :data:`BUILD_ESTIMATE`.
    """
    joined = []
    for record in records:
        model = f"{record.hash[:16]}.onnx"
        estimates = recorded_estimates(record)
        for name, rows in (rescored or {}).items():
            row = rows.get(record.hash)
            if row is not None:
                label = name + RESCORED_SUFFIX if name in record.result.estimates else name
                estimates[label] = {"total": row["total"], "per_node": row["per_node"]}
        build = builds.get(model)
        if build is not None and build.build_estimate is not None:
            per_node = {
                node: row
                for node, row in build.build_estimate.items()
                if node != "total" and isinstance(row, dict)
            }
            estimates[BUILD_ESTIMATE] = {"total": totals(per_node), "per_node": per_node}
        joined.append(Joined(record, model, estimates, build))
    return joined


# --- metrics ----------------------------------------------------------------------------------


def _median(values: Sequence[float]) -> float | None:
    """Median of a sequence, ``None`` if it is empty."""
    ordered = sorted(values)
    if not ordered:
        return None
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


def error_metrics(pairs: Sequence[tuple[float, float]]) -> dict[str, Any]:
    """Error of estimates against synthesized values, given as ``(estimate, synthesized)``.

    ``mape`` and ``bias_median`` (median signed relative error, negative: underestimated) use
    the pairs with a nonzero synthesized value, ``mae`` all pairs; ``spearman`` is ``None``
    with fewer than three pairs or a constant series.
    """
    from scipy import stats

    nonzero = [(e, t) for e, t in pairs if t != 0]
    result: dict[str, Any] = {
        "n": len(pairs),
        "n_nonzero": len(nonzero),
        "mape": None,
        "bias_median": None,
        "mae": None,
        "spearman": None,
    }
    if pairs:
        result["mae"] = sum(abs(e - t) for e, t in pairs) / len(pairs)
    if nonzero:
        result["mape"] = 100.0 * sum(abs(e - t) / abs(t) for e, t in nonzero) / len(nonzero)
        result["bias_median"] = _median([(e - t) / abs(t) for e, t in nonzero])
    estimates = [e for e, _ in pairs]
    truths = [t for _, t in pairs]
    if len(pairs) >= 3 and len(set(estimates)) > 1 and len(set(truths)) > 1:
        rho = float(stats.spearmanr(estimates, truths).statistic)
        result["spearman"] = rho if math.isfinite(rho) else None
    return result


def cost_model_names(joined: Iterable[Joined]) -> list[str]:
    """All cost models of the joined candidates, the analytical one first, in first-seen order."""
    names: list[str] = []
    for item in joined:
        names += [name for name in item.estimates if name not in names]
    return sorted(names, key=lambda name: (name != ANALYTICAL, names.index(name)))


def resource_fidelity(joined: Sequence[Joined]) -> dict[str, Any]:
    """Error metrics of every cost model per resource, against three references.

    ``total``: the whole synthesized stitched IP (FIFOs and width converters included);
    ``layers``: the instances of the layers the oracle estimates; ``categories``: per operator
    category, estimate and synthesis both summed over the nodes of the category. The last two
    need per-instance numbers.
    """
    table: dict[str, Any] = {}
    for name in cost_model_names(joined):
        entry: dict[str, Any] = {"total": {}, "layers": {}, "categories": {}}
        for resource in RESOURCES:
            total_pairs = []
            layer_pairs = []
            category_pairs: dict[str, list[tuple[float, float]]] = {}
            for item in joined:
                estimate = item.estimates.get(name)
                if estimate is None or item.build is None:
                    continue
                estimated = float(normalize(estimate["total"]).get(resource, 0.0))
                total = item.build.total()
                if total is not None:
                    total_pairs.append((estimated, total.get(resource, 0.0)))
                layers = item.build.layers()
                categories = item.build.categories()
                if layers is None or categories is None:
                    continue
                layer_pairs.append((estimated, layers.get(resource, 0.0)))
                estimated_categories = by_category(estimate["per_node"])
                for category in set(estimated_categories) | (set(categories) - INSERTED):
                    category_pairs.setdefault(category, []).append(
                        (
                            estimated_categories.get(category, {}).get(resource, 0.0),
                            categories.get(category, {}).get(resource, 0.0),
                        )
                    )
            entry["total"][resource] = error_metrics(total_pairs)
            entry["layers"][resource] = error_metrics(layer_pairs)
            for category, pairs in sorted(category_pairs.items()):
                entry["categories"].setdefault(category, {})[resource] = error_metrics(pairs)
        table[name] = entry
    return table


def build_outcomes(joined: Sequence[Joined], budget: dict[str, float]) -> dict[str, Any]:
    """Build status of the candidates and the false-feasible rate.

    Every exported candidate is feasible for the oracle. It is false feasible if its build
    failed before it produced synthesis results, or if the synthesized design exceeds the
    resource budget; the budget is checked against the layers the oracle estimates when the
    build has per-instance numbers, against the whole stitched IP otherwise. Per cost model:
    of the candidates it estimates within the budget, how many are over it after synthesis.
    Builds that failed after synthesis (``failed_after_synthesis``, e.g. in the simulation)
    and builds that ran without a synthesis output (``not_synthesized``) are listed but not
    counted. Timing is reported next to it.
    """
    finished = [i for i in joined if i.build is not None and i.build.status != "skipped"]
    built = [i for i in finished if i.build.synthesized]
    failed = [i for i in finished if not i.build.synthesized and i.build.status == "failed"]

    def reference(item: Joined) -> dict[str, float] | None:
        """Synthesized resources the budget applies to."""
        assert item.build is not None
        return item.build.layers() or item.build.total()

    def over(values: dict[str, float] | None) -> bool:
        """Whether ``values`` exceed the budget in any resource."""
        return values is not None and any(values.get(r, 0.0) > limit for r, limit in budget.items())

    outcome: dict[str, Any] = {
        "exported": len(joined),
        "without_run": [item.model for item in joined if item.build is None],
        "skipped": [
            item.model
            for item in joined
            if item.build is not None and item.build.status == "skipped"
        ],
        "finished": len(finished),
        "built": len(built),
        "failed_after_synthesis": [i.model for i in built if i.build.status == "failed"],
        "not_synthesized": [
            i.model for i in finished if not i.build.synthesized and i.build.status != "failed"
        ],
        "build_failed": [item.model for item in failed],
        "build_failed_rate": len(failed) / len(finished) if finished else None,
        "budget": budget or None,
    }
    with_timing = [item for item in built if item.build.ooc and "WNS" in item.build.ooc]
    if with_timing:
        met = sum(float(item.build.ooc["WNS"]) >= 0 for item in with_timing)
        outcome["timing"] = {"n": len(with_timing), "met": met, "met_rate": met / len(with_timing)}
    if budget:
        over_budget = [item for item in built if over(reference(item))]
        outcome["over_budget_after_synthesis"] = [item.model for item in over_budget]
        false_feasible = len(failed) + len(over_budget)
        outcome["false_feasible"] = false_feasible
        outcome["false_feasible_rate"] = false_feasible / len(finished) if finished else None
        per_model = {}
        for name in cost_model_names(joined):
            within = [
                item
                for item in built
                if name in item.estimates and not over(normalize(item.estimates[name]["total"]))
            ]
            exceeded = sum(over(reference(item)) for item in within)
            per_model[name] = {
                "estimated_within_budget": len(within),
                "synthesized_over_budget": exceeded,
                "rate": exceeded / len(within) if within else None,
            }
        outcome["budget_violations"] = per_model
    else:
        outcome["false_feasible"] = len(failed)
        outcome["false_feasible_rate"] = outcome["build_failed_rate"]
    return outcome


def throughput_fidelity(joined: Sequence[Joined]) -> dict[str, Any]:
    """Estimated against simulated throughput of the built candidates.

    The estimate is the oracle's ``max_cycles`` (cycles per frame of the slowest layer), the
    simulation the steady-state interval of the stitched design. ``slower_than_estimated``
    and ``target_missed`` are shares of the simulated candidates.
    """
    points = []
    for item in joined:
        simulated = item.build.simulated() if item.build is not None else None
        cycles = item.record.result.max_cycles
        if simulated is None or not cycles:
            continue
        points.append(
            {
                "hash": item.record.hash,
                "estimated_cycles": float(cycles),
                "simulated_cycles": simulated["interval_cycles"],
                "estimated_fps": item.record.result.est_fps,
                "simulated_fps": simulated["throughput_fps"],
                "target_cycles": item.record.result.target_cycles,
            }
        )
    result: dict[str, Any] = {"n": len(points), "points": points}
    if not points:
        return result
    ratios = [p["simulated_cycles"] / p["estimated_cycles"] for p in points]
    with_target = [p for p in points if p["target_cycles"]]
    result.update(
        {
            "interval_ratio_median": _median(ratios),
            "interval_ratio_max": max(ratios),
            "slower_than_estimated": sum(r > 1.0 for r in ratios) / len(ratios),
            "target_missed": (
                sum(p["simulated_cycles"] > p["target_cycles"] for p in with_target)
                / len(with_target)
                if with_target
                else None
            ),
            **{
                key: value
                for key, value in error_metrics(
                    [(p["estimated_cycles"], p["simulated_cycles"]) for p in points]
                ).items()
                if key in ("mape", "spearman")
            },
        }
    )
    return result


# --- output -----------------------------------------------------------------------------------


def _cell(value: Any) -> str:
    """Format a table cell (``n/a`` for a missing value)."""
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3g}" if abs(value) < 100 else f"{value:,.0f}"
    return str(value)


def _table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    """Format rows as a GitHub-flavoured markdown table."""
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def fidelity_markdown(report: dict[str, Any]) -> str:
    """Render the fidelity report as markdown."""
    outcome = report["builds"]
    parts = ["# Fidelity of the cost models against synthesis\n"]
    parts.append(
        f"{outcome['exported']} exported candidates, {outcome['finished']} with a finished bench "
        f"run, {outcome['built']} synthesized, {len(outcome['build_failed'])} failed builds, "
        f"{len(outcome['without_run'])} without a run.\n"
    )
    rows = [["build failed", len(outcome["build_failed"]), outcome["build_failed_rate"]]]
    if outcome.get("budget"):
        rows.append(
            [
                "over budget after synthesis",
                len(outcome["over_budget_after_synthesis"]),
                len(outcome["over_budget_after_synthesis"]) / outcome["finished"]
                if outcome["finished"]
                else None,
            ]
        )
    rows.append(["false feasible", outcome["false_feasible"], outcome["false_feasible_rate"]])
    if "timing" in outcome:
        rows.append(["timing met", outcome["timing"]["met"], outcome["timing"]["met_rate"]])
    parts.append(_table(["", "candidates", "share"], rows))
    if outcome.get("budget_violations"):
        parts.append(
            "Budget "
            + ", ".join(f"{r}={v:g}" for r, v in outcome["budget"].items())
            + ": candidates a cost model puts within the budget that exceed it once "
            "synthesized.\n"
        )
        parts.append(
            _table(
                ["cost model", "estimated within budget", "synthesized over budget", "rate"],
                [
                    [n, e["estimated_within_budget"], e["synthesized_over_budget"], e["rate"]]
                    for n, e in outcome["budget_violations"].items()
                ],
            )
        )
    headers = ["cost model", "resource", "n", "MAPE %", "median bias", "MAE", "Spearman"]
    for reference, title in (
        ("total", "Whole stitched IP (out-of-context synthesis, FIFOs and DWCs included)"),
        ("layers", "Layers the oracle estimates (per-instance report, no FIFOs and DWCs)"),
    ):
        parts.append(f"## {title}\n")
        parts.append(
            _table(
                headers,
                [
                    [name, resource, m["n"], m["mape"], m["bias_median"], m["mae"], m["spearman"]]
                    for name, entry in report["resources"].items()
                    for resource, m in entry[reference].items()
                    if m["n"]
                ],
            )
        )
    parts.append("## Per operator category\n")
    parts.append(
        _table(
            ["cost model", "category", *headers[1:]],
            [
                [
                    name,
                    category,
                    resource,
                    m["n"],
                    m["mape"],
                    m["bias_median"],
                    m["mae"],
                    m["spearman"],
                ]
                for name, entry in report["resources"].items()
                for category, per_resource in entry["categories"].items()
                for resource, m in per_resource.items()
                if m["n"] and (m["n_nonzero"] or m["mae"])
            ],
        )
    )
    throughput = report["throughput"]
    parts.append("## Throughput\n")
    if throughput["n"]:
        parts.append(
            _table(
                [
                    "candidates",
                    "median simulated/estimated interval",
                    "max",
                    "slower than estimated",
                    "target missed",
                    "Spearman",
                ],
                [
                    [
                        throughput["n"],
                        throughput["interval_ratio_median"],
                        throughput["interval_ratio_max"],
                        throughput["slower_than_estimated"],
                        throughput["target_missed"],
                        throughput["spearman"],
                    ]
                ],
            )
        )
    else:
        parts.append("No simulated throughput in the results.\n")
    return "\n".join(parts)


def write_candidates(joined: Sequence[Joined], path: Path) -> None:
    """Write one CSV line per candidate: build status, synthesized and estimated resources."""
    names = cost_model_names(joined)
    header = ["hash", "model", "run_id", "status", "estimated_cycles", "simulated_cycles"]
    header += [f"synth_total.{r}" for r in RESOURCES] + [f"synth_layers.{r}" for r in RESOURCES]
    header += [f"{name}.{r}" for name in names for r in RESOURCES]
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for item in joined:
            build = item.build
            total = (build.total() if build else None) or {}
            layers = (build.layers() if build else None) or {}
            simulated = (build.simulated() if build else None) or {}
            row: list[Any] = [
                item.record.hash,
                item.model,
                build.run_id if build else "",
                build.status if build else "no run",
                item.record.result.max_cycles or "",
                simulated.get("interval_cycles", ""),
            ]
            row += [total.get(r, "") for r in RESOURCES] + [layers.get(r, "") for r in RESOURCES]
            for name in names:
                estimate = normalize(item.estimates.get(name, {}).get("total", {}))
                row += [estimate.get(r, "") for r in RESOURCES]
            writer.writerow(row)


def _scatter_points(
    joined: Sequence[Joined], name: str, resource: str, reference: str
) -> list[tuple[float, float]]:
    """``(synthesized, estimated)`` of one cost model, resource and reference."""
    points = []
    for item in joined:
        estimate = item.estimates.get(name)
        if estimate is None or item.build is None:
            continue
        truth = item.build.layers() if reference == "layers" else item.build.total()
        if truth is None:
            continue
        points.append((truth.get(resource, 0.0), normalize(estimate["total"]).get(resource, 0.0)))
    return points


def fig_resource_scatter(
    joined: Sequence[Joined], out_dir: Path, resource: str, reference: str
) -> list[Path]:
    """Estimated against synthesized ``resource``, one panel per cost model on shared axes.

    Small multiples keep the cost models apart (they estimate the same designs, so one panel
    would stack the marks on each other); the diagonal is a perfect estimate.
    """
    names = [n for n in cost_model_names(joined) if _scatter_points(joined, n, resource, reference)]
    colors = assign_colors(cost_model_names(joined))
    markers = {n: MARKERS[i % len(MARKERS)] for i, n in enumerate(cost_model_names(joined))}
    columns = min(4, max(1, len(names)))
    rows = max(1, math.ceil(len(names) / columns))
    label = "BRAM (18K blocks)" if resource == "BRAM_18K" else f"{resource}s"
    scope = "layers" if reference == "layers" else "whole stitched IP"
    with matplotlib.rc_context(RC):
        fig, axes = figure((DOUBLE[0] * columns / 4 + 0.6, 1.9 * rows + 0.4), columns, rows)
        flat = [axes] if rows * columns == 1 else list(axes.flat)
        if not names:
            empty_axes(flat[0], "no synthesized candidates")
        every = [p for n in names for p in _scatter_points(joined, n, resource, reference)]
        positive = [v for point in every for v in point if v > 0]
        log = bool(positive) and max(positive) / min(positive) > 30
        low = min(positive) / 1.5 if log else 0.0
        high = max(positive) * 1.5 if log else (max(positive) * 1.08 if positive else 1.0)
        for ax, name in zip(flat, names, strict=False):
            points = _scatter_points(joined, name, resource, reference)
            ax.plot([low, high], [low, high], color=MUTED, linewidth=0.8, zorder=1)
            ax.scatter(
                [max(x, low) for x, _ in points],
                [max(y, low) for _, y in points],
                color=colors[name],
                marker=markers[name],
                s=14,
                edgecolors="white",
                linewidths=0.4,
                zorder=2,
            )
            if log:
                ax.set_xscale("log")
                ax.set_yscale("log")
            ax.set_xlim(low, high)
            ax.set_ylim(low, high)
            ax.set_aspect("equal", adjustable="box")
            ax.set_title(f"{name} (n={len(points)})", loc="left", color=INK_SECONDARY)
        for ax in flat[len(names) :] if names else []:
            ax.set_visible(False)
        fig.supxlabel(f"synthesized {label}, {scope}", fontsize=8)
        fig.supylabel(f"estimated {label}", fontsize=8)
        return save_figure(fig, out_dir, f"fidelity_{resource.lower()}_{reference}")


def fig_throughput(throughput: dict[str, Any], out_dir: Path) -> list[Path]:
    """Plot simulated against estimated cycles per frame of the built candidates."""
    with matplotlib.rc_context(RC):
        fig, ax = figure()
        points = throughput.get("points", [])
        if not points:
            empty_axes(ax, "no simulated candidates")
        else:
            xs = [p["estimated_cycles"] for p in points]
            ys = [p["simulated_cycles"] for p in points]
            low, high = min(xs + ys) / 1.5, max(xs + ys) * 1.5
            ax.plot([low, high], [low, high], color=MUTED, linewidth=0.8, zorder=1)
            ax.scatter(xs, ys, color=SERIES[0], s=14, edgecolors="white", linewidths=0.4)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(low, high)
            ax.set_ylim(low, high)
            ax.set_xlabel("estimated cycles per frame")
            ax.set_ylabel("simulated cycles per frame")
        ax.set_title(f"Interval of the stitched design (n={len(points)})", loc="left")
        return save_figure(fig, out_dir, "fidelity_throughput")


def run_fidelity(
    export_dir: str | Path,
    results_dir: str | Path,
    output_dir: str | Path,
    rescored: Sequence[str | Path] = (),
    budget: dict[str, float] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Join the bench results in ``results_dir`` with the export in ``export_dir`` and report.

    Writes ``fidelity.json``/``.md``, ``candidates.csv`` and the scatter figures into
    ``output_dir`` and returns the report. ``rescored`` are files written by
    ``finn nas rescore`` (their cost models are added); ``budget`` overrides the resource
    budget of the exported oracle configuration for the false-feasible rate.
    """
    say = progress or (lambda _msg: None)
    export_dir, output_dir = Path(export_dir), Path(output_dir)
    records = read_records(export_dir / RECORDS_FILE)
    if not records:
        raise ValueError(f"{export_dir} holds no exported records ({RECORDS_FILE})")
    summary = _read_json(export_dir / EXPORT_SUMMARY_FILE) or {}
    if budget is None:
        budget = (summary.get("oracle") or {}).get("resource_budget") or {}
    budget = {r: float(v) for r, v in budget.items() if float(v) > 0}
    extra: dict[str, dict[str, dict[str, Any]]] = {}
    for path in rescored:
        rows = read_rescored(Path(path))
        first = next(iter(rows.values()), {})
        name = first.get("cost_model") or Path(path).stem.removeprefix("rescored_")
        extra[name] = rows
    builds = read_builds(results_dir)
    joined = join(records, builds, extra)
    say(
        f"{len(records)} exported candidates, {len(builds)} bench runs, "
        f"{sum(item.build is not None for item in joined)} matched"
    )
    report = {
        "export_dir": str(export_dir),
        "results_dir": str(results_dir),
        "cost_models": cost_model_names(joined),
        "run_cost_model": (summary.get("oracle") or {}).get("cost_model"),
        "builds": build_outcomes(joined, budget),
        "resources": resource_fidelity(joined),
        "throughput": throughput_fidelity(joined),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{FIDELITY_FILE}.json").write_text(json.dumps(report, indent=2))
    (output_dir / f"{FIDELITY_FILE}.md").write_text(fidelity_markdown(report))
    write_candidates(joined, output_dir / CANDIDATES_FILE)
    figures = []
    for resource in ("LUT", "BRAM_18K"):
        figures += fig_resource_scatter(joined, output_dir, resource, "total")
        if any(item.build is not None and item.build.instances for item in joined):
            figures += fig_resource_scatter(joined, output_dir, resource, "layers")
    figures += fig_throughput(report["throughput"], output_dir)
    report["figures"] = [p.name for p in figures]
    return report
