"""Tiny QoR model sets and hand-made candidate records for the cost model tests."""

from __future__ import annotations

import hashlib
import numpy as np
from pathlib import Path
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from typing import Any

from finn.nas.evaluate import CandidateEvaluation
from finn.nas.result import EvalResult
from finn.qor.estimator import RESOURCE_TARGETS, QoREstimator
from finn.qor.features import SPECS
from tests.qor.test_estimator import _synthetic_mvau

LUT = RESOURCE_TARGETS["LUT"]
DSP = RESOURCE_TARGETS["DSP"]
BRAM = RESOURCE_TARGETS["BRAM_18K"]


class UnavailableRegressor(KNeighborsRegressor):
    """A regressor whose runtime dependency is missing (as TabPFN without the package)."""

    def check_runtime(self) -> None:
        """Report the missing dependency."""
        raise ImportError("needs the 'nowhere' package")


def training_data():
    """The synthetic MVAU database with a BRAM column."""
    df = _synthetic_mvau()
    df[BRAM] = (df["params.mw"] * df["params.mh"] // 2048).astype(int)
    return df


def fit_set(
    model_dir: Path,
    regressor: Any = None,
    scores: dict[str, float] | None = None,
    scoring: dict[str, str] | None = None,
    extra: dict[str, Any] | None = None,
) -> str:
    """Fit one MVAU model per target in ``scores`` (target -> recorded CV score) and store it.

    ``scoring`` overrides the recorded scoring name per target (default: the LUT one is MAPE,
    the others MAE); ``extra`` is merged into every sidecar.
    """
    model_dir.mkdir(parents=True, exist_ok=True)
    df = training_data()
    for target, score in (scores or {LUT: -0.2}).items():
        est = QoREstimator("mvau", target).fit(
            df, regressor if regressor is not None else KNeighborsRegressor(3)
        )
        default = (
            "neg_mean_absolute_percentage_error" if target == LUT else "neg_mean_absolute_error"
        )
        est.metadata.update(
            {"cv_score": score, "cv_scoring": (scoring or {}).get(target, default), **(extra or {})}
        )
        est.save(str(model_dir))
    return str(model_dir)


def three_sets(tmp_path: Path, any_category: bool = False) -> dict[str, str]:
    """Three sets: ``trees`` (LUT + DSP), ``knn`` (better LUT, BRAM) and an unusable ``tabpfn``.

    ``tabpfn`` records the best LUT score of all, but its regressor cannot be loaded. The
    layout is that of the model store: the base directory holds one set, the others live in
    subdirectories. With ``any_category`` the models record no training categories and
    therefore serve every MVAU, whatever its categorical feature values.
    """
    extra = {"categories": {}} if any_category else None
    store = tmp_path / "store"
    tree = DecisionTreeRegressor(max_depth=4, random_state=0)
    return {
        "trees": fit_set(store, tree, {LUT: -0.30, DSP: -1.0}, extra=extra),
        "knn": fit_set(
            store / "knn", KNeighborsRegressor(3), {LUT: -0.10, BRAM: -2.0}, extra=extra
        ),
        "tabpfn": fit_set(store / "tabpfn", UnavailableRegressor(3), {LUT: -0.05}, extra=extra),
    }


def mvau_rows(count: int, seed: int = 1) -> list[dict[str, Any]]:
    """Feature rows of MVAU nodes inside the training categories, as a record stores them."""
    df = _synthetic_mvau(n=count, seed=seed)[SPECS["mvau"].feature_cols]
    rows = []
    for _, row in df.iterrows():
        features = {}
        for column, value in row.items():
            if isinstance(value, np.generic):
                value = value.item()
            features[column] = None if isinstance(value, float) and np.isnan(value) else value
        rows.append(features)
    return rows


def mvau_entry(features: dict[str, Any]) -> dict[str, Any]:
    """Feature report entry of an MVAU node with the given feature row."""
    backend = features["params.backend"]
    return {
        "op_type": f"MVAU_{backend}",
        "backend": backend,
        "operator": "mvau",
        "features": features,
    }


def analytical_row(lut: float, bram: float = 0.0) -> dict[str, float]:
    """Analytical per-node estimate as ``node_res_estimation`` shapes it."""
    return {
        "BRAM_18K": bram,
        "BRAM_efficiency": 1.0,
        "LUT": lut,
        "URAM": 0.0,
        "URAM_efficiency": 1.0,
        "DSP": 0.0,
    }


def make_record(
    name: str,
    nodes: dict[str, tuple[dict[str, Any], dict[str, float]]],
    feasible: bool = True,
    meta: dict[str, Any] | None = None,
    max_cycles: int = 1000,
) -> CandidateEvaluation:
    """A candidate record with the given nodes: ``node -> (feature entry, analytical row)``."""
    per_node = {node: row for node, (_, row) in nodes.items()}
    total: dict[str, float] = {}
    for row in per_node.values():
        for resource, value in row.items():
            if "efficiency" not in resource:
                total[resource] = total.get(resource, 0.0) + value
    result = EvalResult(
        feasible=feasible,
        resources_total=total,
        resources_per_node=per_node,
        estimates={"analytical": {"total": total, "per_node": per_node}},
        node_features={node: entry for node, (entry, _) in nodes.items()},
        max_cycles=max_cycles,
        target_cycles=2000,
        est_fps=2e8 / max_cycles,
    )
    digest = hashlib.sha256(name.encode()).hexdigest()
    return CandidateEvaluation(genotype={"name": name}, hash=digest, result=result, meta=meta or {})


def hand_made_records(count: int = 12) -> list[CandidateEvaluation]:
    """Candidates of two to three MVAUs plus nodes that cannot be served by any model.

    Every candidate has an unsupported node type and a FIFO-free layer mix; the first one
    also has an MVAU with an unseen memory mode and one of an uncovered variant.
    """
    rows = mvau_rows(3 * count)
    records = []
    for index in range(count):
        nodes = {
            f"MVAU_{k}": (mvau_entry(rows[3 * index + k]), analytical_row(100.0 * (index + k + 1)))
            for k in range(2 + index % 2)
        }
        nodes["StreamingConcat_hls_0"] = (
            {"op_type": "StreamingConcat_hls", "backend": "hls", "operator": None},
            analytical_row(7.0),
        )
        if index == 0:
            unseen = dict(rows[0], **{"params.mem_mode": "external"})
            nodes["MVAU_unseen"] = (mvau_entry(unseen), analytical_row(55.0))
            nodes["MVAU_da"] = (
                {
                    "op_type": "MVAU_rtl",
                    "backend": "rtl",
                    "operator": "mvau",
                    "error": "distributed-arithmetic MVAU is not covered",
                },
                analytical_row(33.0),
            )
        records.append(make_record(f"cand{index}", nodes, feasible=index != count - 1))
    return records
