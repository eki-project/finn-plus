"""Tests of ci/qor/fit_estimators.py helpers."""

import pytest

import importlib.util
import numpy as np
import pandas as pd
import sys
from pathlib import Path

from finn.qor.estimator import RESOURCE_TARGETS, QoREstimator

pytestmark = pytest.mark.qor

SCRIPT = Path(__file__).resolve().parents[2] / "ci" / "qor" / "fit_estimators.py"


@pytest.fixture(scope="module")
def fit_estimators():
    """The script as a module."""
    spec = importlib.util.spec_from_file_location("fit_estimators", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["fit_estimators"] = module
    spec.loader.exec_module(module)
    return module


def test_out_of_fold_table_carries_provenance(fit_estimators):
    n = 6
    df = pd.DataFrame(
        {
            "pipeline_id": [10, 10, 11, 11, 12, 12],
            "pipeline_name": ["a"] * n,
            "commit": ["abc"] * n,
            "date": ["2026-12-01"] * n,
            "params.ch": [16, 32, 64, 16, 32, 64],
            "dut_info.in_width": [8] * n,
            "dtype_bitwidth": [4] * n,
            "metrics.other": [1] * n,
        }
    )
    target = RESOURCE_TARGETS["LUT"]
    df[target] = [10.0, np.nan, 30.0, 40.0, 50.0, 60.0]  # one row without a target
    estimator = QoREstimator("dwc", target)
    estimator.metadata["feature_cols"] = ["params.ch", "dtype_bitwidth"]
    preds = {"A": pd.DataFrame({"y_pred": [1.0, 2.0, 3.0, 4.0, 5.0]})}
    oof = fit_estimators.out_of_fold_table(estimator, df, preds)
    assert list(oof.columns) == [
        "pipeline_id",
        "pipeline_name",
        "commit",
        "date",
        "dut_info.in_width",
        "params.ch",
        "dtype_bitwidth",
        "y_true",
        "A",
    ]
    assert oof["pipeline_id"].tolist() == [10, 11, 11, 12, 12]
    assert oof["y_true"].tolist() == [10.0, 30.0, 40.0, 50.0, 60.0]
    assert oof["A"].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]
