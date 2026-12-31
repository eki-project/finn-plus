"""Cost models of the oracle: where the resource estimates of a folded dataflow graph come from.

The oracle computes the estimates of every configured cost model for every candidate and
stores them side by side (``EvalResult.estimates``); one of them, selected by
``OracleConfig.cost_model``, provides ``resources_total``, i.e. the values the search
optimizes and the resource budget is checked against. That makes two searches that differ only
in the cost model comparable and lets any recorded candidate be re-scored later.

- ``analytical``: FINN's per-layer analytical models (``res_estimation``), always computed.
- one model per entry of ``OracleConfig.qor_model_dirs`` (name -> directory with fitted
  ``finn.qor`` estimators): the empirical models fitted on the microbenchmark database, with
  the analytical value as fallback per node and resource (see
  ``finn.analysis.fpgadataflow.empirical_qor_estimation``).
- one model per entry of ``OracleConfig.cost_composites``: several set directories with a
  selection policy per (operator, target), see :func:`select_models`.

:func:`cost_model_provenance` tells which set, regressor and fit serves every (operator,
target) pair of every cost model; the experiment drivers store it once per run. The module
imports the compiler only inside the functions that estimate a graph, so the selection,
provenance and hashing helpers also work where only ``finn.qor`` is usable (snapshots,
offline re-scoring).
"""

from __future__ import annotations

import hashlib
import json
import math
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from finn.util.exception import FINNConfigurationError

if TYPE_CHECKING:
    from qonnx.core.modelwrapper import ModelWrapper

    from finn.nas.config import CompositeCost, OracleConfig
    from finn.qor.estimator import QoREstimator
    from finn.qor.model_set import QoRModelSet

#: Name of the cost model that is always available.
ANALYTICAL = "analytical"

#: Resource types of an estimate, as ``empirical_qor_estimation.RESOURCE_TYPES`` (which cannot
#: be imported here without the compiler).
RESOURCE_TYPES = ("LUT", "DSP", "BRAM_18K", "URAM")

#: File describing a model snapshot directory (see ``finn.nas.snapshot``).
SNAPSHOT_FILE = "snapshot.json"

PerNode = dict[str, dict[str, float]]


class ModelSetUnavailableError(FINNConfigurationError):
    """A model of a set cannot be used here (missing runtime dependency, broken pickle)."""


class CostModel(Protocol):
    """Estimates the resources of every hardware node of a folded dataflow graph."""

    name: str

    def estimate(self, model: ModelWrapper, fpga_part: str, clk_period_ns: float) -> PerNode:
        """Return ``{node name: {resource: value}}`` like ``res_estimation`` does."""
        ...

    def info(self) -> dict[str, object]:
        """Return provenance of the model (stored once per run, not per candidate)."""
        ...


def _as_floats(per_node: dict[str, dict[str, float | int]]) -> PerNode:
    """Convert the values of a per-node resource report to plain floats (JSON, arithmetic)."""
    return {n: {k: float(v) for k, v in r.items()} for n, r in per_node.items()}


class AnalyticalCost:
    """FINN's analytical per-layer resource models."""

    name = ANALYTICAL

    def estimate(
        self, model: ModelWrapper, fpga_part: str, clk_period_ns: float  # noqa: ARG002
    ) -> PerNode:
        """Run ``res_estimation`` on ``model``."""
        from finn.analysis.fpgadataflow.res_estimation import res_estimation

        return _as_floats(model.analysis(partial(res_estimation, fpgapart=fpga_part)))

    def info(self) -> dict[str, object]:
        """Return provenance of the model."""
        return {"kind": "analytical"}


# --- model set directories: sidecars, files, hashes ------------------------------------------


def pair_key(operator: str, target: str) -> str:
    """Key of an (operator, target) pair in provenance tables: ``operator/target``."""
    return f"{operator}/{target}"


def sidecars(model_dir: str | Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Return the sidecar metadata of every model stored in ``model_dir``.

    Keyed by ``(operator, target)``; only models whose pickle exists are listed (the rule of
    ``QoREstimator.available_models``). Nothing is unpickled, so this works without the
    runtime dependencies of the models.
    """
    from finn.qor.estimator import QoREstimator, model_basename

    found: dict[tuple[str, str], dict[str, Any]] = {}
    for operator, target in QoREstimator.available_models(str(model_dir)):
        path = Path(model_dir) / (model_basename(operator, target) + ".json")
        found[(operator, target)] = json.loads(path.read_text())
    return found


def model_files(model_dir: str | Path) -> list[Path]:
    """Return the files that make up the models of ``model_dir``: pickles and JSON sidecars.

    Everything else a fitting job may leave in the directory (plots, tables, summaries) is not
    part of a model set.
    """
    from finn.qor.estimator import QoREstimator, model_basename

    files: list[Path] = []
    for operator, target in QoREstimator.available_models(str(model_dir)):
        base = Path(model_dir) / model_basename(operator, target)
        files += [base.with_name(base.name + ".json"), base.with_name(base.name + ".pkl")]
    return sorted(files)


def file_hash(path: Path) -> str:
    """SHA-256 of a file's content (hex)."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def combine_hashes(hashes: dict[str, str]) -> str:
    """One SHA-256 over named hashes, independent of the order they were collected in."""
    digest = hashlib.sha256()
    for name in sorted(hashes):
        digest.update(f"{name}\0{hashes[name]}\n".encode())
    return digest.hexdigest()


def content_hash(model_dir: str | Path) -> str:
    """Content hash of a model set: over the names and bytes of its :func:`model_files`.

    Two directories have the same hash exactly if they hold the same models, wherever they
    are; a refit changes it (the sidecar carries the fit date).
    """
    return combine_hashes({path.name: file_hash(path) for path in model_files(model_dir)})


def snapshot_reference(model_dir: str | Path) -> dict[str, Any] | None:
    """Return the snapshot a model set directory belongs to, ``None`` if it is not in one.

    ``{"snapshot_dir", "snapshot_hash", "set", "set_hash"}`` for a directory written by
    ``finn.nas.snapshot.snapshot_models``, so a result can name the snapshot it used.
    """
    model_dir = Path(model_dir)
    description = model_dir.parent / SNAPSHOT_FILE
    if not description.is_file():
        return None
    try:
        snapshot = json.loads(description.read_text())
        entry = snapshot["sets"][model_dir.name]
        return {
            "snapshot_dir": str(model_dir.parent),
            "snapshot_hash": snapshot["hash"],
            "set": model_dir.name,
            "set_hash": entry["hash"],
        }
    except (ValueError, KeyError, TypeError):
        return None


def provenance_row(set_name: str, model_dir: str, meta: dict[str, Any]) -> dict[str, Any]:
    """Describe one stored model: which set, regressor, fit date, sample count and score."""
    row: dict[str, Any] = {
        "set": set_name,
        "model_dir": str(model_dir),
        "regressor": meta.get("regressor"),
        "fitted_at": meta.get("fitted_at"),
        "n_samples": meta.get("n_samples"),
        "cv_scoring": meta.get("cv_scoring"),
        "cv_score": meta.get("cv_score"),
    }
    if "single_predict_ms" in meta:
        row["single_predict_ms"] = meta["single_predict_ms"]
    return row


def set_provenance(
    set_name: str, model_dir: str, check_runtime: bool = False
) -> dict[str, dict[str, Any]]:
    """Provenance of every model of one set directory, keyed by ``operator/target``.

    With ``check_runtime`` every model is loaded once and the row tells whether that worked
    (``loadable``, with the reason if not): a model whose dependencies are missing is skipped
    by ``QoRModelSet.load`` and its nodes silently keep the analytical estimate.
    """
    from finn.qor.estimator import QoREstimator

    table: dict[str, dict[str, Any]] = {}
    for (operator, target), meta in sidecars(model_dir).items():
        row = provenance_row(set_name, model_dir, meta)
        if check_runtime:
            try:
                QoREstimator.load(model_dir, operator, target)
                row["loadable"] = True
            except Exception as exc:  # anything that keeps the model from being used
                row["loadable"] = False
                row["load_error"] = f"{type(exc).__name__}: {exc}"[:300]
        table[pair_key(operator, target)] = row
    return table


# --- loading and selection --------------------------------------------------------------------

#: Model sets loaded in this process, by directory or composite key (unpickling a set takes
#: seconds, a worker evaluates many candidates).
_MODEL_SETS: dict[str, QoRModelSet] = {}


def load_model_set(model_dir: str) -> QoRModelSet:
    """Load the QoR model set in ``model_dir`` once per process.

    Models whose runtime dependencies are missing are skipped with a warning, as a build
    does; use :func:`load_model_set_strict` where that must not go unnoticed.
    """
    from finn.qor.model_set import QoRModelSet

    if model_dir not in _MODEL_SETS:
        models = QoRModelSet.load(model_dir)
        if len(models) == 0:
            raise FINNConfigurationError(f"No QoR models found in {model_dir}.")
        _MODEL_SETS[model_dir] = models
    return _MODEL_SETS[model_dir]


def load_model_set_strict(model_dir: str) -> QoRModelSet:
    """Load every model of ``model_dir`` or raise :class:`ModelSetUnavailableError`.

    For offline scoring, where a set that silently lost models to a missing dependency would
    be reported under its name although the analytical fallback produced the numbers.
    """
    from finn.qor.estimator import QoREstimator
    from finn.qor.model_set import QoRModelSet

    pairs = QoREstimator.available_models(model_dir)
    if not pairs:
        raise ModelSetUnavailableError(f"No QoR models found in {model_dir}.")
    estimators = []
    for operator, target in pairs:
        try:
            estimators.append(QoREstimator.load(model_dir, operator, target))
        except Exception as exc:  # noqa: PERF203 (report which model cannot be used)
            raise ModelSetUnavailableError(
                f"model {operator}/{target} of {model_dir} cannot be used here: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
    return QoRModelSet(estimators, model_dir)


def _finite(value: Any) -> bool:
    """Whether ``value`` is a real, finite number."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def rank_models(candidates: list[tuple[str, dict[str, Any]]]) -> list[tuple[str, dict[str, Any]]]:
    """Order the models of one (operator, target) pair, best first.

    ``candidates`` are ``(set name, sidecar metadata)`` in the order the sets were listed.
    Scores are only comparable under the same scoring, so the scoring used by most candidates
    (the first listed on a tie) decides: its models are ranked by ``cv_score`` (higher is
    better for every scikit-learn scorer), the others follow in the listed order.
    """
    scorings = [m.get("cv_scoring") for _, m in candidates if _finite(m.get("cv_score"))]
    if not scorings:
        return list(candidates)
    reference = max(dict.fromkeys(scorings), key=scorings.count)
    comparable = [
        c
        for c in candidates
        if c[1].get("cv_scoring") == reference and _finite(c[1].get("cv_score"))
    ]
    rest = [c for c in candidates if c not in comparable]
    return sorted(comparable, key=lambda c: -float(c[1]["cv_score"])) + rest


def select_models(
    spec: CompositeCost, load: bool = True
) -> tuple[list[QoREstimator], dict[str, dict[str, Any]]]:
    """Choose one model per (operator, target) among the sets of ``spec``.

    Returns the loaded estimators and the provenance table (``operator/target`` -> the row of
    the chosen model plus ``skipped``: the better-ranked models that were passed over and
    why). The ranking is :func:`rank_models`. ``best`` takes the first model and fails with
    :class:`ModelSetUnavailableError` if it cannot be loaded, so the result never depends on
    what happens to be installed. ``best_fast`` passes over the sets in ``spec.exclude``,
    models slower than ``spec.max_predict_ms`` (if their sidecar records a latency) and
    models that do not load here. A pair no model is left for is listed with ``set: None``
    and keeps the analytical estimate. With ``load=False`` nothing is unpickled and the
    table shows the choice by score and exclusion only.

    ``spec.sources`` narrows the candidates of a resource type to the sets named for it
    (none for ``analytical``); such a set is used even if ``spec.exclude`` lists it, and the
    row of the pair records the restriction as ``sources``.

    The recorded scores were measured on the database of the day each set was fitted; the
    fit date and sample count in the table show how comparable they are.
    """
    from finn.qor.estimator import QoREstimator, resource_target

    resource_of = {resource_target(resource): resource for resource in RESOURCE_TYPES}
    if not spec.sets:
        raise FINNConfigurationError("A composite cost model needs at least one model set.")
    metas = {name: sidecars(model_dir) for name, model_dir in spec.sets.items()}
    empty = [name for name, found in metas.items() if not found]
    if empty:
        raise ModelSetUnavailableError(
            "No QoR models found in " + ", ".join(spec.sets[name] for name in empty) + "."
        )
    pairs = sorted({pair for found in metas.values() for pair in found})
    estimators: list[QoREstimator] = []
    table: dict[str, dict[str, Any]] = {}
    for operator, target in pairs:
        candidates = [
            (name, found[(operator, target)])
            for name, found in metas.items()
            if (operator, target) in found
        ]
        allowed = spec.sources.get(resource_of.get(target, ""))
        if allowed is not None:
            candidates = [c for c in candidates if c[0] in allowed]
        skipped: list[dict[str, Any]] = []
        entry: dict[str, Any] = {"set": None}
        for name, meta in rank_models(candidates):
            row = provenance_row(name, spec.sets[name], meta)
            if spec.policy == "best_fast":
                latency = meta.get("single_predict_ms")
                if name in spec.exclude and allowed is None:
                    skipped.append({**row, "reason": "excluded set"})
                    continue
                limit = spec.max_predict_ms
                if limit is not None and _finite(latency) and float(latency) > limit:
                    skipped.append({**row, "reason": f"{latency} ms per prediction"})
                    continue
            if load:
                try:
                    estimators.append(QoREstimator.load(spec.sets[name], operator, target))
                except Exception as exc:
                    reason = f"{type(exc).__name__}: {exc}"[:300]
                    if spec.policy == "best":
                        raise ModelSetUnavailableError(
                            f"best model for {operator}/{target} (set {name!r}) cannot be used "
                            f"here: {reason}"
                        ) from exc
                    skipped.append({**row, "reason": reason})
                    continue
            entry = row
            break
        entry["skipped"] = skipped
        if allowed is not None:
            entry["sources"] = list(allowed)
        table[pair_key(operator, target)] = entry
    return estimators, table


def _composite_key(spec: CompositeCost) -> str:
    """Cache key of a composite: its complete specification."""
    return "composite:" + json.dumps(spec.to_dict(), sort_keys=True)


def load_composite(spec: CompositeCost) -> QoRModelSet:
    """Select and load the models of a composite once per process."""
    from finn.qor.model_set import QoRModelSet

    key = _composite_key(spec)
    if key not in _MODEL_SETS:
        estimators, _ = select_models(spec)
        if not estimators:
            raise FINNConfigurationError(
                f"The composite cost model ({spec.policy}) has no usable model in "
                + ", ".join(spec.sets.values())
                + "."
            )
        _MODEL_SETS[key] = QoRModelSet(estimators, f"composite:{spec.policy}")
    return _MODEL_SETS[key]


# --- which nodes a model set serves ---------------------------------------------------------


def fallback_resources(entry: dict[str, Any], models: QoRModelSet) -> list[str]:
    """Return the resource types of one node that keep the analytical estimate.

    ``entry`` is the node's row of the feature report (``op_type``, ``operator``, ``features``
    or ``error``). The rules are those of ``empirical_res_estimation``: no model for the
    operator and resource, a variant the database does not cover (``error`` in the entry) or
    a categorical feature value the model has not seen (``QoREstimator.covers``).
    """
    import pandas as pd

    from finn.qor.estimator import resource_target

    features = entry.get("features")
    if not entry.get("operator") or not isinstance(features, dict) or "error" in entry:
        return list(RESOURCE_TYPES)
    frame = pd.DataFrame([features])
    fallback = []
    for resource in RESOURCE_TYPES:
        estimator = models.get(entry.get("op_type", ""), resource_target(resource))
        if estimator is None or not estimator.covers(frame):
            fallback.append(resource)
    return fallback


def fallback_report(
    features: dict[str, dict[str, Any]], models: QoRModelSet
) -> dict[str, list[str]]:
    """Return ``{node: [resources on the analytical fallback]}`` for a feature report.

    Nodes served by a model for every resource type are left out.
    """
    report = {}
    for node, entry in features.items():
        fallback = fallback_resources(entry, models)
        if fallback:
            report[node] = fallback
    return report


class EmpiricalCost:
    """The QoR models of one directory or composite, analytical fallback per node and resource."""

    def __init__(
        self, name: str, model_dir: str | None = None, composite: CompositeCost | None = None
    ) -> None:
        """Bind the cost model ``name`` to the estimators of ``model_dir`` or ``composite``."""
        if (model_dir is None) == (composite is None):
            raise FINNConfigurationError(
                f"Cost model {name!r} needs either a model directory or a composite."
            )
        self.name = name
        self.model_dir = model_dir
        self.composite = composite

    def models(self) -> QoRModelSet:
        """Return the model set behind this cost model (loaded once per process)."""
        if self.composite is not None:
            return load_composite(self.composite)
        assert self.model_dir is not None
        return load_model_set(self.model_dir)

    def estimate(self, model: ModelWrapper, fpga_part: str, clk_period_ns: float) -> PerNode:
        """Run ``empirical_res_estimation`` with the model set of this cost model."""
        from finn.analysis.fpgadataflow.empirical_qor_estimation import empirical_res_estimation

        return _as_floats(
            model.analysis(
                partial(
                    empirical_res_estimation,
                    fpgapart=fpga_part,
                    models=self.models(),
                    clk_period_ns=clk_period_ns,
                )
            )
        )

    def fallback(self, features: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
        """Return the nodes (and resources) of a feature report that this model does not serve."""
        return fallback_report(features, self.models())

    def info(self) -> dict[str, object]:
        """Return provenance of the model."""
        if self.composite is not None:
            return {"kind": "composite", **self.composite.to_dict()}
        return {"kind": "empirical", "model_dir": self.model_dir}

    def provenance(self, check_runtime: bool = True, with_hash: bool = True) -> dict[str, Any]:
        """Describe which stored model serves every (operator, target) pair.

        ``check_runtime`` loads the models to tell whether they are usable here (for a
        composite that is part of the selection); ``with_hash`` adds the content hash of
        every set directory.
        """
        info: dict[str, Any] = dict(self.info())
        if self.composite is not None:
            directories = self.composite.sets
            _, info["models"] = select_models(self.composite, load=check_runtime)
        else:
            assert self.model_dir is not None
            directories = {self.name: self.model_dir}
            info["models"] = set_provenance(self.name, self.model_dir, check_runtime)
        if with_hash:
            info["content_hash"] = {name: content_hash(d) for name, d in directories.items()}
        snapshots = {name: snapshot_reference(d) for name, d in directories.items()}
        if any(snapshots.values()):
            info["snapshot"] = snapshots
        return info


def make_cost_models(oc: OracleConfig) -> list[CostModel]:
    """Instantiate the cost models of an oracle configuration (the analytical one first)."""
    models: list[CostModel] = [AnalyticalCost()]
    for name, model_dir in oc.qor_model_dirs.items():
        if name == ANALYTICAL:
            raise FINNConfigurationError(f"'{ANALYTICAL}' is not a valid QoR model set name.")
        models.append(EmpiricalCost(name, model_dir))
    for name, composite in oc.cost_composites.items():
        if name == ANALYTICAL or name in oc.qor_model_dirs:
            raise FINNConfigurationError(
                f"The composite cost model name {name!r} is already taken."
            )
        models.append(EmpiricalCost(name, composite=composite))
    if oc.cost_model not in {m.name for m in models}:
        raise FINNConfigurationError(
            f"cost_model {oc.cost_model!r} is not configured (available: "
            + ", ".join(m.name for m in models)
            + "); add it to qor_model_dirs or cost_composites."
        )
    return models


def cost_model_provenance(
    oc: OracleConfig, check_runtime: bool = True, with_hash: bool = True
) -> dict[str, dict[str, Any]]:
    """Provenance of every cost model of an oracle configuration, for the run's ``config.json``.

    ``{cost model: {"kind": ..., "models": {"operator/target": {"set", "regressor",
    "fitted_at", "n_samples", "cv_scoring", "cv_score", ...}}}}`` plus the directories and
    their content hashes. A cost model that cannot be described (missing directory, broken
    configuration) carries an ``error`` instead: the provenance is bookkeeping and must not
    stop a run that the oracle itself would report on.
    """
    try:
        models = make_cost_models(oc)
    except FINNConfigurationError as exc:
        return {"": {"error": str(exc)}}
    table: dict[str, dict[str, Any]] = {}
    for model in models:
        describe = getattr(model, "provenance", None)
        if describe is None:
            table[model.name] = dict(model.info())
            continue
        try:
            table[model.name] = describe(check_runtime=check_runtime, with_hash=with_hash)
        except Exception as exc:
            table[model.name] = {**model.info(), "error": f"{type(exc).__name__}: {exc}"[:300]}
    return table


def node_features(model: ModelWrapper, clk_period_ns: float) -> dict[str, dict[str, object]]:
    """Return the feature row of every hardware node, as the QoR models see it.

    Same layout as the ``qor_node_features.json`` report of a build (node name -> op_type,
    backend, operator, features). The rows are what an offline re-scoring with any model set
    needs, so they are recorded for every candidate that reaches the estimates.
    """
    from finn.analysis.fpgadataflow.empirical_qor_estimation import node_feature_report

    return node_feature_report(model, clk_period_ns)
