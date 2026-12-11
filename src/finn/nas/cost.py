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
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Protocol

from finn.analysis.fpgadataflow.res_estimation import res_estimation
from finn.util.exception import FINNConfigurationError

if TYPE_CHECKING:
    from qonnx.core.modelwrapper import ModelWrapper

    from finn.nas.config import OracleConfig
    from finn.qor.model_set import QoRModelSet

#: Name of the cost model that is always available.
ANALYTICAL = "analytical"

PerNode = dict[str, dict[str, float]]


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
        return _as_floats(model.analysis(partial(res_estimation, fpgapart=fpga_part)))

    def info(self) -> dict[str, object]:
        """Return provenance of the model."""
        return {"kind": "analytical"}


#: Model sets loaded in this process, by directory (unpickling a set takes seconds, a worker
#: evaluates many candidates).
_MODEL_SETS: dict[str, QoRModelSet] = {}


def load_model_set(model_dir: str) -> QoRModelSet:
    """Load the QoR model set in ``model_dir`` once per process."""
    from finn.qor.model_set import QoRModelSet

    if model_dir not in _MODEL_SETS:
        models = QoRModelSet.load(model_dir)
        if len(models) == 0:
            raise FINNConfigurationError(f"No QoR models found in {model_dir}.")
        _MODEL_SETS[model_dir] = models
    return _MODEL_SETS[model_dir]


class EmpiricalCost:
    """The QoR models of one directory, analytical fallback per node and resource."""

    def __init__(self, name: str, model_dir: str) -> None:
        """Bind the cost model ``name`` to the fitted estimators in ``model_dir``."""
        self.name = name
        self.model_dir = model_dir

    def estimate(self, model: ModelWrapper, fpga_part: str, clk_period_ns: float) -> PerNode:
        """Run ``empirical_res_estimation`` with the model set of this cost model."""
        from finn.analysis.fpgadataflow.empirical_qor_estimation import empirical_res_estimation

        models = load_model_set(self.model_dir)
        return _as_floats(
            model.analysis(
                partial(
                    empirical_res_estimation,
                    fpgapart=fpga_part,
                    models=models,
                    clk_period_ns=clk_period_ns,
                )
            )
        )

    def info(self) -> dict[str, object]:
        """Return provenance of the model."""
        return {"kind": "empirical", "model_dir": self.model_dir}


def make_cost_models(oc: OracleConfig) -> list[CostModel]:
    """Instantiate the cost models of an oracle configuration (the analytical one first)."""
    models: list[CostModel] = [AnalyticalCost()]
    for name, model_dir in oc.qor_model_dirs.items():
        if name == ANALYTICAL:
            raise FINNConfigurationError(f"'{ANALYTICAL}' is not a valid QoR model set name.")
        models.append(EmpiricalCost(name, model_dir))
    if oc.cost_model not in {m.name for m in models}:
        raise FINNConfigurationError(
            f"cost_model {oc.cost_model!r} is not configured (available: "
            + ", ".join(m.name for m in models)
            + "); add it to qor_model_dirs."
        )
    return models


def node_features(model: ModelWrapper, clk_period_ns: float) -> dict[str, dict[str, object]]:
    """Return the feature row of every hardware node, as the QoR models see it.

    Same layout as the ``qor_node_features.json`` report of a build (node name -> op_type,
    backend, operator, features). The rows are what an offline re-scoring with any model set
    needs, so they are recorded for every candidate that reaches the estimates.
    """
    from finn.analysis.fpgadataflow.empirical_qor_estimation import node_feature_report

    return node_feature_report(model, clk_period_ns)
