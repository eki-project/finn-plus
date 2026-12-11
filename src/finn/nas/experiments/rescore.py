"""Offline re-scoring of recorded candidates with other cost models (``finn nas rescore``).

Every candidate that reached the estimates carries the QoR feature row of each hardware node
(``EvalResult.node_features``) and the analytical per-node estimates. That is all a QoR model
set needs, so any set, including the ones too slow or too heavy for the search loop, can be
evaluated on the candidates of finished runs: the distinct feature rows of all candidates are
predicted per (operator, resource) in batches, and the per-node values are put together with
the analytical fallback under the rules of the build (``empirical_res_estimation``): no model,
a variant the database does not cover, a categorical value the model has not seen.

On top of the re-scored estimates the module answers two questions about the cost models
(the analytical one, the sets recorded during the run, the re-scored sets):

- do they rank the candidates differently (rank correlation and ratio of the totals, overlap
  of the Pareto fronts recomputed under each cost model), and
- how far are the candidates from what the models were fitted on (share of feature rows with
  unseen categorical values or numeric features outside the training range), together with
  the distinct feature rows per operator as a target distribution for further sampling of the
  microbenchmark database.

Nothing here needs the compiler; the model sets need their own runtime dependencies.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from finn.nas.config import CompositeCost
from finn.nas.cost import (
    ANALYTICAL,
    RESOURCE_TYPES,
    ModelSetUnavailableError,
    content_hash,
    load_model_set_strict,
    select_models,
    set_provenance,
    snapshot_reference,
)
from finn.nas.experiments.sampling import CONFIG_FILE, RECORDS_FILE, read_records

if TYPE_CHECKING:
    import numpy as np
    from collections.abc import Callable, Iterable, Sequence

    from finn.nas.evaluate import CandidateEvaluation
    from finn.qor.estimator import QoREstimator
    from finn.qor.model_set import QoRModelSet

#: Records file of a search run (a sampling run and an export write ``samples.jsonl``).
SEARCH_RECORDS_FILE = "records.jsonl"
SUMMARY_FILE = "rescore_summary.json"
COMPARISON_FILE = "comparison"
COVERAGE_FILE = "coverage"
TARGET_DISTRIBUTION_DIR = "target_distribution"
#: Resources the cost models are compared on (keys of an estimate's ``total``).
COMPARED_RESOURCES = ("LUT", "BRAM_18K")
#: Suffix of a re-scored cost model whose name is already used by a recorded one.
RESCORED_SUFFIX = "@rescore"

PerNode = dict[str, dict[str, float]]


# --- loading ----------------------------------------------------------------------------------


@dataclass
class Candidate:
    """One recorded candidate with everything a cost model comparison needs."""

    run: str
    hash: str
    feasible: bool
    #: Feature report of the candidate (node -> op_type, operator, features or error).
    features: dict[str, dict[str, Any]]
    #: Estimates per cost model as recorded (``total`` and ``per_node``), without failed ones.
    estimates: dict[str, dict[str, Any]]
    record: CandidateEvaluation

    @property
    def key(self) -> tuple[str, str]:
        """Identity of the candidate across the runs given to one re-scoring."""
        return (self.run, self.hash)


@dataclass
class Run:
    """The candidates of one sampling or search run (or export) that can be re-scored."""

    name: str
    directory: Path
    config: dict[str, Any]
    candidates: list[Candidate] = field(default_factory=list)
    #: Records without node features or analytical per-node estimates (failed early, or
    #: written before the features were recorded).
    skipped: int = 0


def rescored_file(name: str) -> str:
    """File name of the re-scored estimates of the cost model ``name``."""
    return f"rescored_{name}.jsonl"


def run_names(directories: Sequence[Path]) -> list[str]:
    """Short, distinct names for run directories (the directory name, the path on a clash)."""
    names = [d.name for d in directories]
    return [n if names.count(n) == 1 else str(d) for n, d in zip(names, directories, strict=True)]


def load_run(directory: Path, name: str | None = None) -> Run:
    """Read the candidates of ``directory`` that carry node features, one per genotype hash."""
    directory = Path(directory)
    records = read_records(directory / RECORDS_FILE) or read_records(
        directory / SEARCH_RECORDS_FILE
    )
    config_path = directory / CONFIG_FILE
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    run = Run(name or directory.name, directory, config)
    seen: set[str] = set()
    for record in records:
        if record.hash in seen:
            continue
        estimates = {
            name: entry
            for name, entry in record.result.estimates.items()
            if isinstance(entry.get("per_node"), dict) and isinstance(entry.get("total"), dict)
        }
        features = {
            node: entry
            for node, entry in record.result.node_features.items()
            if node and isinstance(entry, dict)
        }
        if not features or ANALYTICAL not in estimates:
            run.skipped += 1
            continue
        seen.add(record.hash)
        run.candidates.append(
            Candidate(run.name, record.hash, record.result.feasible, features, estimates, record)
        )
    return run


# --- batched prediction -----------------------------------------------------------------------


def totals(per_node: PerNode) -> dict[str, float]:
    """Sum a per-node estimate over the nodes (as ``aggregate_dict_keys`` does in a build)."""
    total: dict[str, float] = {}
    for row in per_node.values():
        for resource, value in row.items():
            if "efficiency" in resource:
                continue
            total[resource] = total.get(resource, 0.0) + float(value)
    return total


def row_key(features: dict[str, Any]) -> str:
    """Canonical key of a feature row (identical rows are predicted once)."""
    return json.dumps(features, sort_keys=True, default=str)


def category_key(value: Any) -> str:
    """Spell a categorical value as a model's recorded categories do."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "None"
    return str(value)


def covers_mask(estimator: QoREstimator, rows: Sequence[dict[str, Any]]) -> np.ndarray:
    """``QoREstimator.covers`` for many feature rows at once (one boolean per row)."""
    import numpy as np

    mask = np.ones(len(rows), dtype=bool)
    categories = estimator.metadata.get("categories")
    if not categories:
        return mask
    for column, allowed in categories.items():
        allowed_set = set(allowed)
        mask &= np.array(
            [column in row and category_key(row[column]) in allowed_set for row in rows],
            dtype=bool,
        )
    return mask


def predict_rows(
    estimator: QoREstimator, rows: Sequence[dict[str, Any]], batch_size: int = 4096
) -> np.ndarray:
    """Predict many feature rows with one estimator, ``batch_size`` rows per forward pass.

    Applies what ``QoREstimator.predict`` applies to a single row: resource counts are clipped
    at zero and rounded. Raises ``ValueError`` if the rows lack a feature column of the model
    (the feature specification changed since the model was fitted).
    """
    import numpy as np
    import pandas as pd

    if estimator.pipeline is None:
        raise ValueError("Estimator is not fitted")
    frame = pd.DataFrame(list(rows))
    columns = estimator.feature_cols
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"feature columns missing from the recorded rows: {missing}")
    chunks = []
    for start in range(0, len(frame), max(1, batch_size)):
        chunk = frame.iloc[start : start + max(1, batch_size)]
        chunks.append(np.asarray(estimator.pipeline.predict(chunk[columns]), dtype=float))
    values = np.concatenate(chunks) if chunks else np.zeros(0)
    if estimator.is_integer_target:
        values = np.rint(np.maximum(values, 0.0))
    return values


def set_device(estimator: QoREstimator, device: str) -> None:
    """Move an estimator whose regressor has a ``device`` parameter (TabPFN) to ``device``."""
    if estimator.pipeline is None:
        return
    regressor = estimator.pipeline.steps[-1][1]
    if "device" in regressor.get_params(deep=False):
        regressor.set_params(device=device)


def predict_distinct(
    models: QoRModelSet,
    candidates: Iterable[Candidate],
    batch_size: int = 4096,
    device: str | None = None,
) -> tuple[dict[tuple[str, str, str], float], dict[str, dict[str, Any]]]:
    """Predict every (operator, resource) pair of ``models`` over all candidates at once.

    Returns the predictions keyed by ``(op_type, resource, row key)`` (only rows the model
    serves) and a per-pair account: distinct rows, how many were predicted, how many are
    outside the model's categories, and the error if the model could not predict at all (all
    its rows then keep the analytical estimate).
    """
    from finn.qor.estimator import resource_target

    distinct: dict[str, dict[str, dict[str, Any]]] = {}
    for candidate in candidates:
        for entry in candidate.features.values():
            features = entry.get("features")
            if entry.get("operator") and isinstance(features, dict) and "error" not in entry:
                distinct.setdefault(entry["op_type"], {}).setdefault(row_key(features), features)
    predictions: dict[tuple[str, str, str], float] = {}
    account: dict[str, dict[str, Any]] = {}
    for op_type in sorted(distinct):
        keys = list(distinct[op_type])
        rows = [distinct[op_type][key] for key in keys]
        for resource in RESOURCE_TYPES:
            estimator = models.get(op_type, resource_target(resource))
            if estimator is None:
                continue
            entry: dict[str, Any] = {
                "regressor": estimator.metadata.get("regressor"),
                "distinct_rows": len(rows),
                "predicted": 0,
                "uncovered": 0,
            }
            account[f"{op_type}/{resource}"] = entry
            covered = covers_mask(estimator, rows)
            entry["uncovered"] = int((~covered).sum())
            selected = [i for i, ok in enumerate(covered) if ok]
            if not selected:
                continue
            try:
                if device is not None:
                    set_device(estimator, device)
                values = predict_rows(estimator, [rows[i] for i in selected], batch_size)
            except Exception as exc:
                entry["error"] = f"{type(exc).__name__}: {exc}"[:300]
                continue
            entry["predicted"] = len(selected)
            for index, value in zip(selected, values, strict=True):
                predictions[(op_type, resource, keys[index])] = float(value)
    return predictions, account


def assemble(
    candidate: Candidate, predictions: dict[tuple[str, str, str], float]
) -> tuple[PerNode, dict[str, list[str]]]:
    """Per-node estimate of one candidate from the predictions, analytical where none exists.

    Returns the estimate and ``{node: [resources on the analytical fallback]}`` (nodes served
    for every resource type are left out).
    """
    per_node: PerNode = {}
    fallback: dict[str, list[str]] = {}
    for node, analytical in candidate.estimates[ANALYTICAL]["per_node"].items():
        values = {resource: float(value) for resource, value in analytical.items()}
        entry = candidate.features.get(node, {})
        features = entry.get("features")
        usable = entry.get("operator") and isinstance(features, dict) and "error" not in entry
        key = row_key(features) if usable else ""
        missed = []
        for resource in RESOURCE_TYPES:
            value = predictions.get((entry.get("op_type", ""), resource, key)) if usable else None
            if value is None:
                missed.append(resource)
            else:
                values[resource] = value
        per_node[node] = values
        if missed:
            fallback[node] = missed
    return per_node, fallback


def rescore(
    models: QoRModelSet,
    candidates: Sequence[Candidate],
    batch_size: int = 4096,
    device: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Estimate all ``candidates`` with ``models``; return one row per candidate and the account.

    A row holds ``run``, ``hash``, ``feasible``, ``total``, ``per_node``, ``fallback`` and
    ``fallback_share`` (the part of every total that comes from the analytical estimate).
    """
    predictions, account = predict_distinct(models, candidates, batch_size, device)
    rows = []
    for candidate in candidates:
        per_node, fallback = assemble(candidate, predictions)
        total = totals(per_node)
        share = {}
        for resource in RESOURCE_TYPES:
            analytical = sum(
                per_node[node].get(resource, 0.0)
                for node, missed in fallback.items()
                if resource in missed
            )
            if total.get(resource):
                share[resource] = analytical / total[resource]
        rows.append(
            {
                "run": candidate.run,
                "hash": candidate.hash,
                "feasible": candidate.feasible,
                "total": total,
                "per_node": per_node,
                "fallback": fallback,
                "fallback_share": share,
            }
        )
    return rows, account


def read_rescored(path: Path) -> dict[str, dict[str, Any]]:
    """Read a re-scored estimates file; ``{candidate hash: row}`` (first row per hash)."""
    rows: dict[str, dict[str, Any]] = {}
    with Path(path).open() as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows.setdefault(row["hash"], row)
    return rows


# --- comparison of cost models -------------------------------------------------------------


def _percentile(ordered: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile ``q`` (0..1) of an ascending sequence."""
    position = q * (len(ordered) - 1)
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _number(value: float) -> float | None:
    """Return a finite float, or ``None`` (JSON has no NaN)."""
    return float(value) if math.isfinite(value) else None


def pair_statistics(a: Sequence[float], b: Sequence[float]) -> dict[str, Any]:
    """Rank correlation of two estimates of the same candidates and the ratio ``b / a``.

    Spearman and Kendall are ``None`` with fewer than three candidates or a constant series;
    the ratio statistics (median, 5th and 95th percentile) use the candidates with ``a > 0``.
    """
    from scipy import stats

    result: dict[str, Any] = {"n": len(a), "spearman": None, "kendall": None}
    if len(a) >= 3 and len(set(a)) > 1 and len(set(b)) > 1:
        result["spearman"] = _number(float(stats.spearmanr(a, b).statistic))
        result["kendall"] = _number(float(stats.kendalltau(a, b).statistic))
    ratios = sorted(y / x for x, y in zip(a, b, strict=True) if x > 0)
    result["ratio_n"] = len(ratios)
    for name, q in (("ratio_median", 0.5), ("ratio_p05", 0.05), ("ratio_p95", 0.95)):
        result[name] = _percentile(ratios, q) if ratios else None
    return result


def compare_totals(
    estimates: dict[str, dict[tuple[str, str], dict[str, float]]],
    keys: Sequence[tuple[str, str]],
    resources: Sequence[str] = COMPARED_RESOURCES,
) -> dict[str, list[dict[str, Any]]]:
    """Pairwise statistics of the cost models' totals over the candidates ``keys``.

    ``estimates`` maps a cost model to ``{candidate key: totals}``. Per resource one entry
    per pair ``a``/``b`` of cost models (in the given order), over the candidates both have.
    """
    names = list(estimates)
    table: dict[str, list[dict[str, Any]]] = {}
    for resource in resources:
        pairs = []
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                common = [
                    k
                    for k in keys
                    if resource in estimates[a].get(k, {}) and resource in estimates[b].get(k, {})
                ]
                stats = pair_statistics(
                    [estimates[a][k][resource] for k in common],
                    [estimates[b][k][resource] for k in common],
                )
                pairs.append({"a": a, "b": b, **stats})
        table[resource] = pairs
    return table


def recomputed_fronts(
    run: Run, estimates: dict[str, dict[tuple[str, str], dict[str, float]]]
) -> dict[str, Any] | None:
    """Pareto fronts of a search run recomputed under every cost model, and their overlap.

    The objectives are those of the run's configuration: the resource objectives take the
    totals of the cost model in question, the others (quality, cycles) keep the recorded
    objective values. Candidates are the feasible ones with recorded values; a candidate
    that exceeds the run's explicit resource budget under a cost model is left out of that
    model's front (``over_budget``). Returns ``None`` for a run without a search
    configuration.
    """
    from finn.nas.search import OBJECTIVE_DIRECTIONS, RESOURCE_KEYS, nondominated, to_losses

    objectives = (run.config.get("search") or {}).get("objectives")
    if not objectives:
        return None
    directions = [OBJECTIVE_DIRECTIONS[name] for name in objectives]
    oracle = (run.config.get("evaluator") or {}).get("oracle") or {}
    budget = {r: float(v) for r, v in (oracle.get("resource_budget") or {}).items() if v}
    pool = [
        c for c in run.candidates if c.feasible and isinstance(c.record.meta.get("values"), list)
    ]
    fronts: dict[str, set[str]] = {}
    over_budget: dict[str, int] = {}
    for name, table in estimates.items():
        entries = []
        over_budget[name] = 0
        for candidate in pool:
            total = table.get(candidate.key)
            if total is None:
                continue
            if any(total.get(r, 0.0) > limit for r, limit in budget.items()):
                over_budget[name] += 1
                continue
            values = [
                float(total.get(RESOURCE_KEYS[objective], 0.0))
                if objective in RESOURCE_KEYS
                else float(candidate.record.meta["values"][index])
                for index, objective in enumerate(objectives)
            ]
            entries.append((candidate.hash, to_losses(values, directions)))
        fronts[name] = {entries[i][0] for i in nondominated([losses for _, losses in entries])}
    names = list(fronts)
    overlap = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            common = len(fronts[a] & fronts[b])
            union = len(fronts[a] | fronts[b])
            overlap.append(
                {
                    "a": a,
                    "b": b,
                    "common": common,
                    "jaccard": common / union if union else None,
                    "a_in_b": common / len(fronts[a]) if fronts[a] else None,
                    "b_in_a": common / len(fronts[b]) if fronts[b] else None,
                }
            )
    return {
        "objectives": list(objectives),
        "candidates": len(pool),
        "run_cost_model": oracle.get("cost_model", ANALYTICAL),
        "front_size": {name: len(front) for name, front in fronts.items()},
        "over_budget": over_budget,
        "overlap": overlap,
        "fronts": {name: sorted(front) for name, front in fronts.items()},
    }


def compare_cost_models(
    runs: Sequence[Run], rescored: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    """Compare the analytical, the recorded and the re-scored cost models.

    Per scope (``all`` candidates of all runs, and each run): the pairwise rank correlation
    and ratio of the total LUT and BRAM estimates over the feasible candidates, and for
    search runs the overlap of the recomputed Pareto fronts.
    """
    estimates: dict[str, dict[tuple[str, str], dict[str, float]]] = {ANALYTICAL: {}}
    for run in runs:
        for candidate in run.candidates:
            for name, entry in candidate.estimates.items():
                estimates.setdefault(name, {})[candidate.key] = entry["total"]
    recorded = set(estimates)
    for name, rows in rescored.items():
        label = name + RESCORED_SUFFIX if name in recorded else name
        estimates[label] = {(row["run"], row["hash"]): row["total"] for row in rows}
    scopes: dict[str, Any] = {}
    feasible_all = [c.key for run in runs for c in run.candidates if c.feasible]
    scopes["all"] = {
        "candidates": sum(len(run.candidates) for run in runs),
        "feasible": len(feasible_all),
        "resources": compare_totals(estimates, feasible_all),
    }
    for run in runs:
        feasible = [c.key for c in run.candidates if c.feasible]
        scope: dict[str, Any] = {
            "candidates": len(run.candidates),
            "feasible": len(feasible),
            "resources": compare_totals(estimates, feasible),
        }
        fronts = recomputed_fronts(run, estimates)
        if fronts is not None:
            scope["fronts"] = fronts
        scopes[run.name] = scope
    return {"cost_models": list(estimates), "scopes": scopes}


def _cell(value: Any, digits: int = 3) -> str:
    """Format a table cell (``n/a`` for a missing value)."""
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _markdown_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    """Format rows as a GitHub-flavoured markdown table."""
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def comparison_markdown(comparison: dict[str, Any]) -> str:
    """Render :func:`compare_cost_models` as markdown (one section per scope)."""
    parts = ["# Cost model comparison\n"]
    parts.append("Cost models: " + ", ".join(f"`{n}`" for n in comparison["cost_models"]) + "\n")
    parts.append(
        "Rank correlations and ratios (`b / a`) of the total estimates over the feasible "
        "candidates; fronts are recomputed under every cost model with the run's objectives.\n"
    )
    for name, scope in comparison["scopes"].items():
        parts.append(f"## {name}\n")
        parts.append(f"{scope['feasible']} feasible of {scope['candidates']} candidates.\n")
        for resource, pairs in scope["resources"].items():
            parts.append(f"### {resource}\n")
            parts.append(
                _markdown_table(
                    ["a", "b", "n", "Spearman", "Kendall", "median b/a", "p5", "p95"],
                    [
                        [
                            p["a"],
                            p["b"],
                            p["n"],
                            p["spearman"],
                            p["kendall"],
                            p["ratio_median"],
                            p["ratio_p05"],
                            p["ratio_p95"],
                        ]
                        for p in pairs
                    ],
                )
            )
        fronts = scope.get("fronts")
        if fronts:
            parts.append("### Pareto fronts\n")
            parts.append(
                f"Objectives: {', '.join(fronts['objectives'])}; {fronts['candidates']} feasible "
                f"candidates with objective values; searched with `{fronts['run_cost_model']}`.\n"
            )
            parts.append(
                _markdown_table(
                    ["cost model", "front size", "over budget"],
                    [
                        [n, size, fronts["over_budget"].get(n, 0)]
                        for n, size in fronts["front_size"].items()
                    ],
                )
            )
            parts.append(
                _markdown_table(
                    ["a", "b", "common", "Jaccard", "a in b", "b in a"],
                    [
                        [o["a"], o["b"], o["common"], o["jaccard"], o["a_in_b"], o["b_in_a"]]
                        for o in fronts["overlap"]
                    ],
                )
            )
    return "\n".join(parts)


# --- coverage ---------------------------------------------------------------------------------


def _is_number(value: Any) -> bool:
    """Whether ``value`` is a finite number (booleans do not count)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def operator_rows(
    candidates: Iterable[Candidate],
) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, dict[str, Any]]]:
    """Group the feature rows of all candidates by operator.

    Returns ``{operator: {row key: {"op_type", "features", "count", "candidates"}}}`` with the
    number of nodes and of distinct candidates per distinct row, and per operator (or, for
    node types without a feature specification, per op_type) the node count, the nodes of
    uncovered variants and the analytical LUT estimate behind them.
    """
    rows: dict[str, dict[str, dict[str, Any]]] = {}
    usage: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        analytical = candidate.estimates[ANALYTICAL]["per_node"]
        seen: set[tuple[str, str]] = set()
        for node, entry in candidate.features.items():
            operator = entry.get("operator")
            name = operator or f"({entry.get('op_type')})"
            stats = usage.setdefault(
                name,
                {"supported": bool(operator), "nodes": 0, "uncovered_variant": 0, "lut": 0.0},
            )
            stats["nodes"] += 1
            stats["lut"] += float(analytical.get(node, {}).get("LUT", 0.0))
            features = entry.get("features")
            if not operator:
                continue
            if "error" in entry or not isinstance(features, dict):
                stats["uncovered_variant"] += 1
                continue
            key = row_key({"op_type": entry.get("op_type"), **features})
            row = rows.setdefault(operator, {}).setdefault(
                key,
                {
                    "op_type": entry.get("op_type"),
                    "features": features,
                    "count": 0,
                    "candidates": 0,
                },
            )
            row["count"] += 1
            if (operator, key) not in seen:
                seen.add((operator, key))
                row["candidates"] += 1
    return rows, usage


def model_coverage(estimator: QoREstimator, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """How far feature rows (``features`` and ``count`` each) are from a model's training data.

    Shares are over the nodes (rows weighted by their count). ``unseen_category`` is the share
    the model does not cover (it falls back to the analytical estimate), with the unseen
    values per categorical column. ``numeric`` lists, per numeric feature the model recorded a
    training range for, the share below and above it and the observed range; it is ``None``
    for a model fitted before the ranges were recorded, and ``out_of_range`` likewise.
    """
    total = sum(row["count"] for row in rows) or 1
    covered = covers_mask(estimator, [row["features"] for row in rows])
    report: dict[str, Any] = {
        "regressor": estimator.metadata.get("regressor"),
        "n_samples": estimator.metadata.get("n_samples"),
        "unseen_category": sum(r["count"] for r, ok in zip(rows, covered, strict=True) if not ok)
        / total,
        "categories": {},
        "numeric": None,
        "out_of_range": None,
    }
    for column, allowed in (estimator.metadata.get("categories") or {}).items():
        unseen: Counter[str] = Counter()
        for row in rows:
            value = category_key(row["features"].get(column))
            if column not in row["features"] or value not in allowed:
                unseen[value] += row["count"]
        if unseen:
            report["categories"][column] = {
                "share": sum(unseen.values()) / total,
                "unseen": dict(unseen.most_common(10)),
            }
    ranges = estimator.metadata.get("numeric_ranges")
    if isinstance(ranges, dict) and ranges:
        report["numeric"] = {}
        outside = 0
        for row in rows:
            features = row["features"]
            if any(
                _is_number(features.get(c)) and not lo <= float(features[c]) <= hi
                for c, (lo, hi) in ranges.items()
            ):
                outside += row["count"]
        report["out_of_range"] = outside / total
        for column, (lo, hi) in ranges.items():
            values = [
                (float(r["features"][column]), r["count"])
                for r in rows
                if _is_number(r["features"].get(column))
            ]
            if not values:
                continue
            below = sum(count for value, count in values if value < lo)
            above = sum(count for value, count in values if value > hi)
            if below or above:
                report["numeric"][column] = {
                    "below": below / total,
                    "above": above / total,
                    "training_range": [lo, hi],
                    "observed_range": [min(v for v, _ in values), max(v for v, _ in values)],
                }
    return report


def coverage_report(
    candidates: Sequence[Candidate], model_sets: dict[str, QoRModelSet]
) -> dict[str, Any]:
    """Coverage of the candidates' feature rows by every model set, per operator and resource.

    ``operators`` describes what the candidates consist of (nodes, distinct rows, share of
    the analytical LUT estimate, node types without a feature specification in parentheses),
    ``sets`` what every model set knows about those rows (:func:`model_coverage`); an
    operator and resource without a model in a set is listed with ``model: False``.
    """
    from finn.qor.estimator import resource_target

    rows, usage = operator_rows(candidates)
    lut_total = sum(stats["lut"] for stats in usage.values()) or 1.0
    operators = {
        name: {
            "supported": stats["supported"],
            "nodes": stats["nodes"],
            "distinct_rows": len(rows.get(name, {})),
            "uncovered_variant": stats["uncovered_variant"],
            "analytical_lut_share": stats["lut"] / lut_total,
        }
        for name, stats in sorted(usage.items(), key=lambda item: -item[1]["lut"])
    }
    sets: dict[str, Any] = {}
    for set_name, models in model_sets.items():
        per_operator: dict[str, Any] = {}
        for operator, distinct in rows.items():
            by_op_type: dict[str, list[dict[str, Any]]] = {}
            for row in distinct.values():
                by_op_type.setdefault(row["op_type"], []).append(row)
            per_resource: dict[str, Any] = {}
            for resource in RESOURCE_TYPES:
                # the estimators of an operator are shared by its op_types
                estimator = next(
                    (
                        e
                        for e in (
                            models.get(op_type, resource_target(resource)) for op_type in by_op_type
                        )
                        if e is not None
                    ),
                    None,
                )
                if estimator is None:
                    per_resource[resource] = {"model": False}
                else:
                    per_resource[resource] = {
                        "model": True,
                        **model_coverage(estimator, list(distinct.values())),
                    }
            per_operator[operator] = per_resource
        sets[set_name] = per_operator
    return {"operators": operators, "sets": sets}


def coverage_markdown(coverage: dict[str, Any]) -> str:
    """Render :func:`coverage_report` as markdown."""
    parts = ["# Coverage of the NAS candidates by the QoR models\n"]
    parts.append(
        "Shares are over hardware nodes. Operators in parentheses have no feature "
        "specification (no empirical model can exist).\n"
    )
    parts.append(
        _markdown_table(
            ["operator", "nodes", "distinct rows", "uncovered variant", "analytical LUT share"],
            [
                [
                    name,
                    entry["nodes"],
                    entry["distinct_rows"],
                    entry["uncovered_variant"],
                    entry["analytical_lut_share"],
                ]
                for name, entry in coverage["operators"].items()
            ],
        )
    )
    for set_name, per_operator in coverage["sets"].items():
        parts.append(f"## Model set `{set_name}`\n")
        rows = []
        details = []
        for operator, per_resource in per_operator.items():
            for resource, entry in per_resource.items():
                if not entry["model"]:
                    rows.append([operator, resource, "no model", None, None, None])
                    continue
                rows.append(
                    [
                        operator,
                        resource,
                        entry["regressor"],
                        entry["unseen_category"],
                        entry["out_of_range"],
                        "not recorded"
                        if entry["numeric"] is None
                        else ", ".join(entry["numeric"]) or "-",
                    ]
                )
                for column, info in entry["categories"].items():
                    details.append(
                        f"- {operator}/{resource} `{column}`: {info['share']:.1%} unseen ("
                        + ", ".join(f"{v}: {n}" for v, n in info["unseen"].items())
                        + ")"
                    )
                for column, info in (entry["numeric"] or {}).items():
                    details.append(
                        f"- {operator}/{resource} `{column}`: {info['below']:.1%} below, "
                        f"{info['above']:.1%} above the training range "
                        f"{info['training_range']} (observed {info['observed_range']})"
                    )
        parts.append(
            _markdown_table(
                [
                    "operator",
                    "resource",
                    "regressor",
                    "unseen category",
                    "out of range",
                    "features out of range",
                ],
                rows,
            )
        )
        if details:
            parts.append("\n".join(details) + "\n")
    return "\n".join(parts)


def write_target_distribution(candidates: Sequence[Candidate], out_dir: Path) -> list[Path]:
    """Write the distinct feature rows per operator as CSV (``<operator>.csv``).

    One line per distinct row with the op_type, the feature columns, ``count`` (nodes with
    this row over all candidates) and ``candidates`` (candidates that contain it), most
    frequent first: the distribution of operator configurations the search space produces.
    """
    rows, _ = operator_rows(candidates)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for operator, distinct in sorted(rows.items()):
        columns: list[str] = []
        for row in distinct.values():
            columns += [c for c in row["features"] if c not in columns]
        path = out_dir / f"{operator}.csv"
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["op_type", *columns, "count", "candidates"])
            for row in sorted(distinct.values(), key=lambda r: -r["count"]):
                writer.writerow(
                    [
                        row["op_type"],
                        *(
                            "" if row["features"].get(c) is None else row["features"][c]
                            for c in columns
                        ),
                        row["count"],
                        row["candidates"],
                    ]
                )
        written.append(path)
    return written


# --- driver -----------------------------------------------------------------------------------


def _load_set(name: str, spec: str | CompositeCost) -> tuple[QoRModelSet, dict[str, Any]]:
    """Load a model set directory or composite completely; return it with its provenance."""
    from finn.qor.model_set import QoRModelSet

    if isinstance(spec, CompositeCost):
        estimators, table = select_models(spec)
        if not estimators:
            raise ModelSetUnavailableError(f"composite {name!r} has no usable model")
        info: dict[str, Any] = {
            "kind": "composite",
            **spec.to_dict(),
            "content_hash": {n: content_hash(d) for n, d in spec.sets.items()},
            "snapshot": {n: snapshot_reference(d) for n, d in spec.sets.items()},
            "models": table,
        }
        return QoRModelSet(estimators, f"composite:{spec.policy}"), info
    models = load_model_set_strict(spec)
    info = {
        "kind": "empirical",
        "model_dir": spec,
        "content_hash": content_hash(spec),
        "snapshot": snapshot_reference(spec),
        "models": set_provenance(name, spec),
    }
    return models, info


def run_rescore(
    output_dir: str | Path,
    run_dirs: Sequence[str | Path],
    sets: dict[str, str],
    composites: dict[str, CompositeCost] | None = None,
    device: str | None = None,
    batch_size: int = 4096,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Re-score the candidates of ``run_dirs`` with the given model sets and compare.

    Writes into ``output_dir``: ``rescored_<set>.jsonl`` per usable set (one line per
    candidate: totals, per-node values, fallbacks), ``comparison.json``/``.md``,
    ``coverage.json``/``.md``, ``target_distribution/<operator>.csv`` and
    ``rescore_summary.json``, which is also returned. A set (or composite) that cannot be
    loaded completely here, e.g. because a runtime dependency is missing, is skipped and
    listed with the reason.
    """
    say = progress or (lambda _msg: None)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    directories = [Path(d) for d in run_dirs]
    runs = [load_run(d, n) for d, n in zip(directories, run_names(directories), strict=True)]
    candidates = [c for run in runs for c in run.candidates]
    for run in runs:
        say(
            f"{run.name}: {len(run.candidates)} candidates with node features "
            f"({sum(c.feasible for c in run.candidates)} feasible), {run.skipped} records without"
        )
    specs: dict[str, str | CompositeCost] = {**sets, **(composites or {})}
    if ANALYTICAL in specs:
        raise ValueError(f"'{ANALYTICAL}' is not a valid model set name")
    loaded: dict[str, QoRModelSet] = {}
    summary_sets: dict[str, Any] = {}
    rescored: dict[str, list[dict[str, Any]]] = {}
    for name, spec in specs.items():
        try:
            models, info = _load_set(name, spec)
        except Exception as exc:  # a set that cannot run here must not stop the others
            reason = f"{type(exc).__name__}: {exc}"[:500]
            say(f"skipping model set {name!r}: {reason}")
            summary_sets[name] = {"status": "skipped", "reason": reason}
            continue
        loaded[name] = models
        say(f"model set {name!r}: predicting {len(candidates)} candidates")
        rows, account = rescore(models, candidates, batch_size, device)
        rescored[name] = rows
        path = output_dir / rescored_file(name)
        with path.open("w") as f:
            for row in rows:
                f.write(json.dumps({"cost_model": name, **row}) + "\n")
        summary_sets[name] = {
            "status": "ok",
            "file": path.name,
            "candidates": len(rows),
            "pairs": account,
            **info,
        }
    comparison = compare_cost_models(runs, rescored)
    (output_dir / f"{COMPARISON_FILE}.json").write_text(json.dumps(comparison, indent=2))
    (output_dir / f"{COMPARISON_FILE}.md").write_text(comparison_markdown(comparison))
    coverage = coverage_report(candidates, loaded)
    (output_dir / f"{COVERAGE_FILE}.json").write_text(json.dumps(coverage, indent=2))
    (output_dir / f"{COVERAGE_FILE}.md").write_text(coverage_markdown(coverage))
    distribution = write_target_distribution(candidates, output_dir / TARGET_DISTRIBUTION_DIR)
    summary = {
        "runs": {
            run.name: {
                "directory": str(run.directory),
                "candidates": len(run.candidates),
                "feasible": sum(c.feasible for c in run.candidates),
                "records_without_features": run.skipped,
            }
            for run in runs
        },
        "device": device,
        "sets": summary_sets,
        "cost_models": comparison["cost_models"],
        "target_distribution": [p.name for p in distribution],
    }
    (output_dir / SUMMARY_FILE).write_text(json.dumps(summary, indent=2))
    return summary
