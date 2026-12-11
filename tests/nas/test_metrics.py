"""Tests of the cross-run metrics: normalization, unit-box hypervolume, attainment surfaces."""

from __future__ import annotations

import pytest

import itertools
import math
import random

from finn.nas.evaluate import CandidateEvaluation
from finn.nas.experiments.metrics import (
    Normalization,
    Scale,
    attainment_summary,
    attainment_surface,
    fit_normalization,
    has_cost_model,
    hypervolume_history,
    hypervolume_unit_2d,
    hypervolume_unit_3d,
    median_level,
    quality_label,
    record_resources,
    staircase_value,
)
from finn.nas.result import EvalResult


def _evaluation(
    i: int,
    lut: float,
    synflow: float | None,
    bram: float = 0.0,
    feasible: bool = True,
    accuracy: float | None = None,
    estimates: dict | None = None,
) -> CandidateEvaluation:
    """A record with the given estimates, synflow score and (optionally) training accuracy."""
    result = EvalResult(
        feasible=feasible,
        resources_total={"LUT": lut, "BRAM_18K": bram} if feasible else {},
        estimates=estimates or {},
    )
    scores = {} if synflow is None else {"synflow": synflow}
    return CandidateEvaluation(
        genotype={"id": i},
        hash=f"h{i}",
        result=result,
        proxies={"scores": scores, "errors": {}},
        training=None if accuracy is None else {"best_val_acc": accuracy},
        params=10 * (i + 1),
    )


@pytest.mark.util
class TestScale:
    """Transforms and losses of a single axis."""

    def test_log_loss_and_clipping(self) -> None:
        scale = Scale(0.0, 2.0, "log10")
        assert scale.loss(10) == pytest.approx(0.5)
        assert scale.loss(1) == 0.0
        # Beyond the nadir the loss exceeds 1 (the hypervolume then ignores the point) ...
        assert scale.loss(1000) == pytest.approx(1.5)
        # ... beyond the ideal it is clipped, and values outside the domain have no loss.
        assert scale.loss(0.1) == 0.0
        assert scale.loss(0) is None and scale.loss(-3) is None
        assert scale.loss(None) is None and scale.loss(math.nan) is None

    def test_maximized_log1p_identity_and_degenerate(self) -> None:
        assert Scale(0.0, 2.0, "log10", maximize=True).loss(10) == pytest.approx(0.5)
        assert Scale(0.0, 2.0, "log10", maximize=True).loss(100) == 0.0
        assert Scale(0.0, 1.0, "log1p").loss(9) == pytest.approx(1.0)
        assert Scale(0.0, 1.0, "log1p").loss(0) == 0.0
        assert Scale(0.0, 1.0, "identity", maximize=True).loss(0.6) == pytest.approx(0.4)
        # An axis without spread carries no information: every value is ideal.
        assert Scale(3.0, 3.0, "log10").loss(1000) == 0.0

    def test_quality_label(self) -> None:
        assert quality_label("proxy:synflow") == "synflow"
        assert quality_label("train:3") == "train:3"
        assert quality_label("params") == "params"


@pytest.mark.util
class TestNormalization:
    """Fitting the bounds on records and normalizing records with them."""

    def _records(self) -> list[CandidateEvaluation]:
        return [
            _evaluation(0, 100.0, 1e2, bram=0.0),
            _evaluation(1, 1000.0, 1e4, bram=9.0),
            _evaluation(2, 10000.0, 1e6, bram=99.0),
            _evaluation(3, 1e7, 1e9, feasible=False),  # infeasible: never part of the bounds
            _evaluation(4, 500.0, None),  # feasible without a score
            _evaluation(5, 500.0, -5.0),  # non-positive score on a log axis
        ]

    def test_fit_and_losses(self) -> None:
        records = self._records()
        norm = fit_normalization([("proxy:synflow", records)])
        quality = norm.quality["proxy:synflow"]
        assert (quality.lo, quality.hi, quality.maximize) == (2.0, 6.0, True)
        assert (norm.lut.lo, norm.lut.hi) == (2.0, 4.0)
        assert norm.bram.hi == pytest.approx(2.0)
        assert norm.lut_reference == "maximum"
        assert norm.losses(records[1], "proxy:synflow") == pytest.approx((0.5, 0.5, 0.5))
        assert norm.losses(records[0], "proxy:synflow") == pytest.approx((1.0, 0.0, 0.0))
        assert norm.losses(records[2], "proxy:synflow") == pytest.approx((0.0, 1.0, 1.0))
        for unusable in records[3:]:
            assert norm.losses(unusable, "proxy:synflow") is None
        assert norm.losses(records[1], "proxy:nwot") is None  # no bounds for that signal
        assert "100..10,000 LUTs" in norm.describe()

    def test_reference_budget_and_round_trip(self) -> None:
        records = self._records()
        explicit = fit_normalization([("proxy:synflow", records)], reference_lut=1e6)
        assert explicit.lut.hi == pytest.approx(6.0) and explicit.lut_reference == "explicit"
        assert explicit.losses(records[1], "proxy:synflow")[1] == pytest.approx(0.25)
        budget = fit_normalization(
            [("proxy:synflow", records)], budget={"LUT": 1e5, "BRAM_18K": 999.0}
        )
        assert budget.lut.hi == pytest.approx(5.0) and budget.lut_reference == "budget"
        assert budget.bram.hi == pytest.approx(3.0)
        again = Normalization.from_dict(budget.to_dict())
        assert again == budget

    def test_trained_quality_and_params(self) -> None:
        records = [_evaluation(i, 100.0 * (i + 1), 1.0, accuracy=0.2 * (i + 1)) for i in range(3)]
        norm = fit_normalization([("train:3", records), ("params", records)])
        assert norm.quality["train:3"] == Scale(0.0, 1.0, "identity", maximize=True)
        assert norm.losses(records[1], "train:3")[0] == pytest.approx(0.6)
        # Parameter counts 10, 20, 30 on a log axis.
        params = norm.quality["params"]
        assert (params.lo, params.hi) == pytest.approx((1.0, math.log10(30)))
        assert norm.losses(records[2], "params")[0] == 0.0

    def test_cost_model_selection(self) -> None:
        record = _evaluation(0, 100.0, 1e2, estimates={"emp": {"total": {"LUT": 1000.0}}})
        old = _evaluation(1, 10000.0, 1e4)  # written before the cost models existed
        assert record_resources(record)["LUT"] == 100.0
        assert record_resources(record, "emp")["LUT"] == 1000.0
        assert record_resources(old, "emp")["LUT"] == 10000.0
        assert has_cost_model(record, "emp") and not has_cost_model(old, "emp")
        norm = fit_normalization([("proxy:synflow", [record, old])], cost_model="emp")
        assert (norm.lut.lo, norm.lut.hi, norm.cost_model) == (3.0, 4.0, "emp")
        assert norm.losses(record, "proxy:synflow", "emp")[1] == 0.0


@pytest.mark.util
class TestHypervolume:
    """Unit-box hypervolumes on hand-checkable point sets."""

    def test_2d(self) -> None:
        assert hypervolume_unit_2d([]) == 0.0
        assert hypervolume_unit_2d([(0.5, 0.5)]) == pytest.approx(0.25)
        # Two rectangles 0.25 and 0.1875 overlapping in 0.125.
        points = [(0.5, 0.5), (0.25, 0.75)]
        assert hypervolume_unit_2d(points) == pytest.approx(0.3125)
        # Dominated points and points on or beyond the reference add nothing.
        assert hypervolume_unit_2d([*points, (0.6, 0.6), (1.0, 0.1), (0.1, 1.5)]) == pytest.approx(
            0.3125
        )
        assert hypervolume_unit_2d([(0.0, 0.0)]) == pytest.approx(1.0)

    def test_3d(self) -> None:
        assert hypervolume_unit_3d([]) == 0.0
        assert hypervolume_unit_3d([(0.5, 0.5, 0.5)]) == pytest.approx(0.125)
        # 0.125 + 0.046875 - overlap 0.03125
        assert hypervolume_unit_3d([(0.5, 0.5, 0.5), (0.25, 0.75, 0.75)]) == pytest.approx(0.140625)
        # With the third objective at its ideal the volume is the 2-D area.
        flat = [(0.5, 0.5, 0.0), (0.25, 0.75, 0.0)]
        assert hypervolume_unit_3d(flat) == pytest.approx(0.3125)
        assert hypervolume_unit_3d([(0.5, 0.5, 1.0)]) == 0.0

    def test_3d_against_cell_count(self) -> None:
        """Points on a grid of eighths: the volume is the number of dominated cells / 512."""
        rng = random.Random(1)
        for _ in range(20):
            points = [
                tuple(rng.randrange(8) / 8 for _ in range(3)) for _ in range(rng.randrange(1, 9))
            ]
            cells = sum(
                any(all(p[d] <= cell[d] / 8 for d in range(3)) for p in points)
                for cell in itertools.product(range(8), repeat=3)
            )
            assert hypervolume_unit_3d(points) == pytest.approx(cells / 512)
            area = sum(
                any(p[0] <= x / 8 and p[1] <= y / 8 for p in points)
                for x, y in itertools.product(range(8), repeat=2)
            )
            assert hypervolume_unit_2d(points) == pytest.approx(area / 64)

    def test_history(self) -> None:
        points = [(0, (0.5, 0.5, 0.0)), (2, (0.25, 0.75, 0.0)), (2, (0.9, 0.9, 0.0))]
        assert hypervolume_history(points, 4) == pytest.approx([0.25, 0.25, 0.3125, 0.3125])
        assert hypervolume_history([], 2) == [0.0, 0.0]
        assert hypervolume_history(points, 0) == []


@pytest.mark.util
class TestAttainment:
    """Empirical attainment surfaces of (cost, quality) point sets."""

    RUN_A = [(1.0, 1.0), (3.0, 3.0), (3.5, 2.0)]  # the last point is dominated
    RUN_B = [(2.0, 2.0), (4.0, 5.0)]
    RUN_C = [(1.0, 4.0)]

    def test_two_runs(self) -> None:
        runs = [self.RUN_A, self.RUN_B]
        # Attained by at least one run: the front of the union.
        assert attainment_surface(runs, 1) == [(1.0, 1.0), (2.0, 2.0), (3.0, 3.0), (4.0, 5.0)]
        # Attained by both: nothing below cost 2 (run B has no point there).
        assert attainment_surface(runs, 2) == [(2.0, 1.0), (3.0, 2.0), (4.0, 3.0)]
        summary = attainment_summary(runs)
        assert summary["best"] == summary["median"] == attainment_surface(runs, 1)
        assert summary["worst"] == attainment_surface(runs, 2)

    def test_three_runs_median(self) -> None:
        runs = [self.RUN_A, self.RUN_B, self.RUN_C]
        assert attainment_surface(runs, 2) == [(1.0, 1.0), (2.0, 2.0), (3.0, 3.0), (4.0, 4.0)]
        assert attainment_surface(runs, 3) == [(2.0, 1.0), (3.0, 2.0), (4.0, 3.0)]
        assert attainment_surface(runs, 1) == [(1.0, 4.0), (4.0, 5.0)]
        assert attainment_summary(runs)["median"] == attainment_surface(runs, 2)

    def test_single_run_and_edge_cases(self) -> None:
        assert attainment_surface([self.RUN_A], 1) == [(1.0, 1.0), (3.0, 3.0)]
        assert attainment_summary([]) == {"best": [], "median": [], "worst": []}
        with pytest.raises(ValueError, match="k must be"):
            attainment_surface([self.RUN_A], 2)
        # A run without points attains nothing: the worst surface is empty.
        assert attainment_surface([self.RUN_A, []], 2) == []
        assert [median_level(n) for n in (1, 2, 3, 4, 5)] == [1, 1, 2, 2, 3]

    def test_staircase_value(self) -> None:
        surface = [(2.0, 1.0), (3.0, 2.0)]
        assert math.isnan(staircase_value(surface, 1.0))
        assert staircase_value(surface, 2.0) == 1.0
        assert staircase_value(surface, 2.5) == 1.0
        assert staircase_value(surface, 10.0) == 2.0
