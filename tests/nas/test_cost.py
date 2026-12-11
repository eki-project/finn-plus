"""Cost models, the explicit resource budget and the throughput sweep of the oracle."""

import pytest

from pathlib import Path

from finn.nas import FailureCategory, FinnOracle, FoldingSpec, OracleConfig
from finn.nas.cost import ANALYTICAL, make_cost_models
from finn.nas.pipeline import device_fit, resource_budget
from finn.util.exception import FINNConfigurationError

pytest.importorskip("brevitas")
models = pytest.importorskip("tests.nas.models")
TinyCNN, TinyMLP = models.TinyCNN, models.TinyMLP

FPGA_PART = "xczu28dr-ffvg1517-2-e"


def _config(tmp_path: Path, **kwargs) -> OracleConfig:
    base = {
        "fpga_part": FPGA_PART,
        "synth_clk_period_ns": 5.0,
        "folding": FoldingSpec(target_fps=1000),
        "isolation": "inprocess",
        "work_dir": str(tmp_path / "oracle"),
    }
    base.update(kwargs)
    return OracleConfig(**base)


def _model_set(tmp_path: Path) -> str:
    """Fit a tiny MVAU LUT model on synthetic data and return its directory."""
    from sklearn.neighbors import KNeighborsRegressor

    from finn.qor.estimator import RESOURCE_TARGETS, QoREstimator
    from tests.qor.test_estimator import _synthetic_mvau

    model_dir = tmp_path / "qor_models"
    model_dir.mkdir()
    est = QoREstimator("mvau", RESOURCE_TARGETS["LUT"]).fit(
        _synthetic_mvau(), KNeighborsRegressor(3)
    )
    est.save(str(model_dir))
    return str(model_dir)


@pytest.mark.util
class TestBudgetAndConfig:
    """Budget resolution and cost model configuration without running the oracle."""

    def test_explicit_budget_replaces_board(self) -> None:
        board = OracleConfig(board="Pynq-Z1", max_utilization=0.5)
        assert resource_budget(board)["LUT"] == pytest.approx(53200 * 0.5)
        explicit = OracleConfig(board="Pynq-Z1", resource_budget={"LUT": 20000, "DSP": 0})
        assert resource_budget(explicit) == {"LUT": 20000.0}
        assert device_fit(explicit, {"LUT": 30000.0, "BRAM_18K": 999.0}) == {"LUT": 1.5}
        assert resource_budget(OracleConfig(fpga_part=FPGA_PART)) == {}

    def test_config_round_trip_and_hash(self) -> None:
        config = OracleConfig(
            fpga_part=FPGA_PART,
            resource_budget={"LUT": 1.0},
            qor_model_dirs={"trees": "/models"},
            cost_model="trees",
            throughput_sweep=(100, 10000),
        )
        again = OracleConfig.from_dict(config.to_dict())
        assert again == config and again.throughput_sweep == (100, 10000)
        relevant = config.hash_relevant()
        assert relevant["cost_model"] == "trees" and relevant["throughput_sweep"] == [100, 10000]

    def test_unknown_cost_model_is_a_config_error(self) -> None:
        assert [m.name for m in make_cost_models(OracleConfig(fpga_part=FPGA_PART))] == [ANALYTICAL]
        with pytest.raises(FINNConfigurationError):
            make_cost_models(OracleConfig(fpga_part=FPGA_PART, cost_model="trees"))
        with pytest.raises(FINNConfigurationError):
            make_cost_models(OracleConfig(fpga_part=FPGA_PART, qor_model_dirs={ANALYTICAL: "/x"}))


@pytest.mark.fpgadataflow
class TestCostModels:
    """Analytical and empirical estimates side by side on real candidates."""

    def test_analytical_estimates_and_features_are_recorded(self, tmp_path: Path) -> None:
        res = FinnOracle(_config(tmp_path)).evaluate(TinyCNN(), TinyCNN.input_shape)
        assert res.feasible, (res.failure_category, res.failure_message)
        assert res.cost_model == ANALYTICAL and set(res.estimates) == {ANALYTICAL}
        assert res.estimates[ANALYTICAL]["total"] == res.resources_total
        assert res.estimates[ANALYTICAL]["per_node"] == res.resources_per_node
        operators = {row.get("operator") for row in res.node_features.values()}
        assert {"mvau", "swg"} <= operators
        mvau = next(r for r in res.node_features.values() if r.get("operator") == "mvau")
        assert mvau["features"] and "error" not in mvau
        assert res.target_cycles == 200_000 and not res.throughput_sweep

    def test_empirical_cost_model_next_to_analytical(self, tmp_path: Path) -> None:
        model_dir = _model_set(tmp_path)
        recorded = FinnOracle(_config(tmp_path, qor_model_dirs={"knn": model_dir})).evaluate(
            TinyMLP(), TinyMLP.input_shape
        )
        assert recorded.feasible, (recorded.failure_category, recorded.failure_message)
        assert set(recorded.estimates) == {ANALYTICAL, "knn"}
        assert recorded.cost_model == ANALYTICAL
        assert recorded.resources_total == recorded.estimates[ANALYTICAL]["total"]
        analytical = recorded.estimates[ANALYTICAL]["per_node"]
        empirical = recorded.estimates["knn"]["per_node"]
        assert set(analytical) == set(empirical)
        for node, row in empirical.items():
            # only the LUTs of the MVAUs have a model, everything else falls back
            for resource, value in row.items():
                if resource != "LUT" or not node.startswith("MVAU"):
                    assert value == analytical[node][resource]
        selected = FinnOracle(
            _config(tmp_path, qor_model_dirs={"knn": model_dir}, cost_model="knn")
        ).evaluate(TinyMLP(), TinyMLP.input_shape)
        assert selected.cost_model == "knn"
        assert selected.resources_total == recorded.estimates["knn"]["total"]

    def test_missing_model_dir_is_not_the_candidates_fault(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty"
        empty.mkdir()
        # recorded only: the candidate stays feasible, the entry carries the error
        res = FinnOracle(_config(tmp_path, qor_model_dirs={"none": str(empty)})).evaluate(
            TinyMLP(), TinyMLP.input_shape
        )
        assert res.feasible and "error" in res.estimates["none"]
        # selected: the evaluation itself failed
        res = FinnOracle(
            _config(tmp_path, qor_model_dirs={"none": str(empty)}, cost_model="none")
        ).evaluate(TinyMLP(), TinyMLP.input_shape)
        assert not res.feasible
        assert res.failure_category in {
            FailureCategory.CONFIG_ERROR,
            FailureCategory.INTERNAL_ERROR,
        }

    def test_explicit_budget_rejects(self, tmp_path: Path) -> None:
        ok = FinnOracle(_config(tmp_path)).evaluate(TinyCNN(), TinyCNN.input_shape)
        assert ok.feasible and ok.device_fit == {}
        tight = FinnOracle(
            _config(tmp_path, resource_budget={"LUT": ok.resources_total["LUT"] / 2})
        ).evaluate(TinyCNN(), TinyCNN.input_shape)
        assert tight.failure_category == FailureCategory.RESOURCE_BUDGET_EXCEEDED
        assert tight.device_fit["LUT"] == pytest.approx(2.0)

    def test_throughput_sweep_is_extra_data(self, tmp_path: Path) -> None:
        plain = FinnOracle(_config(tmp_path)).evaluate(TinyCNN(), TinyCNN.input_shape)
        swept = FinnOracle(_config(tmp_path, throughput_sweep=(10, 1000, 1_000_000))).evaluate(
            TinyCNN(), TinyCNN.input_shape
        )
        assert swept.feasible and swept.resources_total == plain.resources_total
        assert [p["target_fps"] for p in swept.throughput_sweep] == [10, 1000, 1_000_000]
        slow, same, fast = swept.throughput_sweep
        assert all("error" not in p for p in swept.throughput_sweep), swept.throughput_sweep
        assert same["estimates"][ANALYTICAL] == plain.resources_total
        assert same["max_cycles"] == plain.max_cycles and same["target_met"]
        assert slow["estimates"][ANALYTICAL]["LUT"] <= same["estimates"][ANALYTICAL]["LUT"]
        assert fast["max_cycles"] <= same["max_cycles"]
        assert fast["estimates"][ANALYTICAL]["LUT"] >= same["estimates"][ANALYTICAL]["LUT"]
        assert "sweep" in swept.timings_s

    def test_strict_throughput_target(self, tmp_path: Path) -> None:
        folding = FoldingSpec(target_fps=100_000_000, require_target_met=True)
        res = FinnOracle(_config(tmp_path, folding=folding)).evaluate(
            TinyCNN(), TinyCNN.input_shape
        )
        assert res.failure_category == FailureCategory.THROUGHPUT_TARGET_MISSED
        assert res.max_cycles > res.target_cycles
