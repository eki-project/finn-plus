"""Tests of the outcome comparison per arm and stage (``finn nas report --fronts``)."""

from __future__ import annotations

import pytest

import json
import math
from click.testing import CliRunner
from pathlib import Path
from typing import Any

from finn.interface.run_finn import nas_report
from finn.nas.experiments.report import render_all
from finn.nas.experiments.report_fronts import (
    budget_label,
    is_front_training,
    legacy_front_training,
    load_front_training,
    outcome_by_stage,
    outcome_metrics,
    render_fronts,
    rescored_totals,
    resolve_reference_lut,
    row_resources,
    stage_series,
    training_hours,
)
from finn.nas.experiments.report_search import BASELINE_ARM, arm_styles
from tests.nas.synthetic_runs import (
    evaluation,
    training_row,
    write_front_training,
    write_run,
    write_training_dir,
)

A, B = "graded_synflow", "graded_train3"


def _output(root: Path, **kwargs: Any) -> Path:
    """A train-fronts output with two arms sharing ``h3``, a baseline and two stages."""
    emp = {"emp": {"LUT": 16000.0}}
    stage1 = [
        training_row("h1", 1000.0, 0.20, [A]),
        training_row("h2", 2000.0, 0.30, [A]),
        training_row("h3", 8000.0, 0.40, [A, B], estimates_by_model=emp),
        training_row("h4", 500.0, 0.25, [B], reused=B),
        training_row("h5", 4000.0, 0.30, [BASELINE_ARM]),
        training_row("h6", 1500.0, 0.15, [BASELINE_ARM]),
        training_row("h7", 3000.0, None, [BASELINE_ARM], error="boom"),
    ]
    stage2 = [
        training_row("h2", 2000.0, 0.50, [A], stage=2, epochs=30, seconds=3600.0),
        training_row("h3", 8000.0, 0.60, [A, B], stage=2, epochs=30, seconds=3600.0),
    ]
    return write_front_training(root / "train_fronts", {1: stage1, 2: stage2}, **kwargs)


def _search_dirs(root: Path) -> list[Path]:
    """The two search runs behind the arms: recorded cost, estimates of a second cost model."""
    dirs = []
    for name, hashes, cpu, gpu in ((A, (1, 2, 3), 7200.0, None), (B, (3, 4), 3600.0, 1800.0)):
        records = [evaluation(i, 1000.0 * i, 10.0 + i, t) for t, i in enumerate(hashes)]
        for record in records:
            record.hash = f"h{record.hash[-1]}"
            record.seconds = 100.0
        directory = write_run(root / f"search_{name}", records)
        summary = json.loads((directory / "summary.json").read_text())
        summary["oracle_cpu_seconds"] = cpu
        if gpu is not None:
            summary["train_seconds"] = gpu
        (directory / "summary.json").write_text(json.dumps(summary))
        dirs.append(directory)
    return dirs


@pytest.mark.util
class TestMetrics:
    """Outcome numbers on hand-made points."""

    POINTS = [(1000.0, 20.0), (1500.0, 15.0), (2000.0, 30.0), (4000.0, 30.0), (8000.0, 40.0)]

    def test_outcome_metrics(self) -> None:
        metrics = outcome_metrics(self.POINTS, (1000, 2000, 5000, 10000), 10000.0, floor_lut=100.0)
        assert metrics["n"] == 5 and metrics["max_acc"] == 40.0 and metrics["median_acc"] == 30.0
        assert metrics["median_lut"] == 2000.0
        assert metrics["best_within"] == {"1000": 20.0, "2000": 30.0, "5000": 30.0, "10000": 40.0}
        # 1000..2000 at 20 %, 2000..8000 at 30 %, 8000..10000 at 40 % of 100 % x 10000 LUTs.
        assert metrics["hv"] == pytest.approx((1000 * 20 + 6000 * 30 + 2000 * 40) / 1e6)
        # The same staircase on a log10 axis from 100 to 10000 LUTs (two decades).
        log = math.log10
        area = (log(2000) - 3) * 20 + (log(8000) - log(2000)) * 30 + (4 - log(8000)) * 40
        assert metrics["hv_log"] == pytest.approx(area / 200)

    def test_reference_and_floor(self) -> None:
        # Candidates above the reference contribute nothing; cheaper than the floor counts
        # as the floor.
        metrics = outcome_metrics([(50.0, 10.0), (20000.0, 90.0)], (1000,), 10000.0, 100.0)
        assert metrics["hv"] == pytest.approx((10000 - 50) * 10 / 1e6)
        assert metrics["hv_log"] == pytest.approx(2 * 10 / 200)
        assert metrics["best_within"] == {"1000": 10.0}
        empty = outcome_metrics([], (1000,), 10000.0)
        assert empty["n"] == 0 and math.isnan(empty["hv"]) and math.isnan(empty["max_acc"])
        assert math.isnan(outcome_metrics(self.POINTS, (), 0.0)["hv"])

    def test_resolve_reference(self) -> None:
        assert resolve_reference_lut(5e4, {"LUT": 2e4}, [1.0]) == (5e4, "given explicitly")
        assert resolve_reference_lut(None, {"LUT": 2e4}, [1.0]) == (
            2e4,
            "the LUT budget of the runs",
        )
        assert resolve_reference_lut(None, {"BRAM_18K": 5}, [1.0, 7.0])[0] == 7.0
        assert resolve_reference_lut(None, None, []) == (0.0, "the largest candidate of all series")
        assert [budget_label(b) for b in (500, 1000, 2500, 50000)] == ["500", "1k", "2.5k", "50k"]


@pytest.mark.util
class TestFrontOutcome:
    """Loading a train-fronts output and the per-arm tables."""

    def test_load_and_series(self, tmp_path: Path) -> None:
        directory = _output(tmp_path)
        assert is_front_training(directory) and not is_front_training(directory / "stage1")
        data = load_front_training(directory)
        assert [(s.key, s.epochs, len(s.rows), len(s.usable)) for s in data.stages] == [
            ("1", 3, 7, 6),
            ("2", 30, 2, 2),
        ]
        assert data.stages[1].label == "stage 2 (30 epochs)"
        assert data.arms == [A, B, BASELINE_ARM]
        series, missing = stage_series(data, data.stages[0])
        points = {s.name: sorted(s.points) for s in series}
        assert missing == 0
        assert points[A] == [(1000.0, 1000.0, 20.0), (2000.0, 1000.0, 30.0), (8000.0, 1000.0, 40.0)]
        assert [p[0] for p in points[B]] == [500.0, 8000.0]  # the shared candidate counts for both
        assert len(points[BASELINE_ARM]) == 2  # the errored row is left out
        # Reused results cost nothing here; a shared candidate counts for each of its arms.
        assert training_hours(data, A, "1") == pytest.approx(0.3)
        assert training_hours(data, B, "1") == pytest.approx(0.1)
        assert training_hours(data, A, "2") == pytest.approx(2.3)
        assert training_hours(data, B, "2") == pytest.approx(1.1)

    def test_table_figures_and_costs(self, tmp_path: Path) -> None:
        directory = _output(tmp_path)
        searches = _search_dirs(tmp_path)
        out = tmp_path / "out"
        written = render_fronts(directory, out, search=searches, reference_lut=10000.0)
        for name in ("fronts_outcome_stage1", "fronts_outcome_stage2"):
            for suffix in (".pdf", ".png"):
                assert (out / f"{name}{suffix}").stat().st_size > 0
        assert out / "fronts_outcome_summary.md" in written
        table = (out / "fronts_outcome_summary.md").read_text()
        assert "### Stage 1 (3 epochs)" in table and "### Stage 2 (30 epochs)" in table
        stage1, stage2 = table.split("### Stage 2")
        # n, median/max accuracy, median LUTs, best accuracy within 1k..50k LUTs, HV, HV (log),
        # the search's oracle CPU hours and training GPU hours, the post-search training hours.
        assert (
            "| graded synflow | 3 | 30.0 % | 40.0 % | 2,000 | 20.0 % | 30.0 % | 30.0 % | 40.0 % "
            "| 40.0 % | 40.0 % | 0.28 | 0.14 | 2 | 0 | 0.3 |" in stage1
        )
        assert (
            "| graded train3 | 2 | 40.0 % | 40.0 % | 8,000 | 25.0 % | 25.0 % | 25.0 % | 40.0 % "
            "| 40.0 % | 40.0 % |" in stage1
        )
        assert "| 1 | 0.5 | 0.1 |" in next(ln for ln in stage1.splitlines() if "train3" in ln)
        baseline = next(ln for ln in stage1.splitlines() if "random feasible" in ln)
        assert baseline.startswith(
            "| random feasible | 2 | 30.0 % | 30.0 % | 4,000 | n/a | 15.0 % |"
        )
        # The failed training of the baseline took its time as well.
        assert baseline.endswith("| n/a | n/a | 0.3 |")
        assert "| graded synflow | 2 | 60.0 % | 60.0 % | 8,000 | n/a | 50.0 % |" in stage2
        assert "| 2 | 0 | 2.3 |" in next(ln for ln in stage2.splitlines() if "graded synflow" in ln)
        assert "10,000 LUTs (given explicitly)" in table
        numbers = json.loads((out / "fronts_outcome.json").read_text())
        arm = numbers["stages"]["1"]["arms"][A]
        assert arm["hv"] == pytest.approx(0.28) and arm["best_within"]["5000"] == 30.0
        assert numbers["stages"]["1"]["arms"][BASELINE_ARM]["best_within"]["1000"] is None
        assert numbers["costs"][B] == {"oracle_cpu_hours": 1.0, "train_gpu_hours": 0.5}

    def test_seed_architecture_is_a_row_of_its_own(self, tmp_path: Path) -> None:
        reference = "seed_architecture"
        rows = [
            training_row("h1", 1000.0, 0.20, [A]),
            training_row("h2", 2000.0, 0.30, [A, reference]),
            training_row("h8", 6000.0, 0.35, [reference]),
            training_row("h5", 4000.0, 0.30, [BASELINE_ARM]),
        ]
        directory = write_front_training(tmp_path / "train_fronts", {1: rows})
        assert load_front_training(directory).arms == [A, reference, BASELINE_ARM]
        out = tmp_path / "out"
        render_fronts(directory, out, search=_search_dirs(tmp_path), reference_lut=10000.0)
        table = (out / "fronts_outcome_summary.md").read_text()
        row = next(ln for ln in table.splitlines() if ln.startswith("| seed architecture"))
        assert row.startswith("| seed architecture | 2 | 35.0 % | 35.0 % | 6,000 |")
        assert row.endswith("| n/a | n/a | 0.2 |")  # no search of its own to charge

    def test_reference_from_budget_or_maximum(self, tmp_path: Path) -> None:
        data = load_front_training(_output(tmp_path / "a"))
        outcome = outcome_by_stage(data)
        assert (outcome["reference_lut"], outcome["reference_source"]) == (
            8000.0,
            "the largest candidate of all series",
        )
        budgeted = load_front_training(_output(tmp_path / "b", resource_budget={"LUT": 20000.0}))
        outcome = outcome_by_stage(budgeted)
        assert (outcome["reference_lut"], outcome["reference_source"]) == (
            20000.0,
            "the LUT budget of the runs",
        )
        hv = outcome["stages"]["1"]["arms"][A]["hv"]
        assert hv == pytest.approx((1000 * 20 + 6000 * 30 + 12000 * 40) / (100 * 20000))

    def test_cost_model(self, tmp_path: Path) -> None:
        directory = _output(tmp_path)
        data = load_front_training(directory)
        rows = {r["hash"]: r for r in data.stages[0].rows}
        assert row_resources(rows["h3"]) == (
            {"LUT": 8000.0, "BRAM_18K": 1.0, "URAM": 0.0, "DSP": 0.0},
            True,
        )
        assert row_resources(rows["h3"], "emp") == ({"LUT": 16000.0}, True)
        assert row_resources(rows["h1"], "emp")[1] is False  # keeps its own estimate
        assert row_resources(rows["h1"], "analytical")[1] is True  # its own model was asked for
        assert row_resources(rows["h1"], "emp", {"h1": {"LUT": 7.0}}) == ({"LUT": 7.0}, True)
        # Only h3 carries an "emp" estimate in its row: the other five usable rows keep theirs.
        outcome = outcome_by_stage(data, cost_model="emp")
        assert outcome["unconverted"] == 5 and outcome["reference_lut"] == 16000.0
        # The search records carry "emp" estimates (twice the analytical value) for h1..h4.
        out = tmp_path / "out"
        render_fronts(directory, out, search=_search_dirs(tmp_path), cost_model="emp")
        numbers = json.loads((out / "fronts_outcome.json").read_text())
        assert numbers["cost_model"] == "emp" and numbers["unconverted"] == 2  # the baseline
        assert numbers["stages"]["1"]["arms"][A]["median_lut"] == 4000.0
        table = (out / "fronts_outcome_summary.md").read_text()
        assert "cost model `emp` (2 candidates have no such estimate" in table

    def test_rescored_estimates(self, tmp_path: Path) -> None:
        """Totals of a ``finn nas rescore`` output are further cost models of the cost axis."""
        directory = _output(tmp_path)
        rescore = tmp_path / "rescore"
        rescore.mkdir()
        with (rescore / "rescored_tabpfn.jsonl").open("w") as f:
            for name, lut in (("h1", 1100.0), ("h2", 2200.0), ("h3", 8800.0), ("h5", 4400.0)):
                row = {
                    "run": "x",
                    "hash": name,
                    "total": {"LUT": lut},
                    "per_node": {"n": {"LUT": lut}},
                }
                f.write(json.dumps(row) + "\n")
        totals = rescored_totals(rescore)
        assert list(totals) == ["tabpfn"] and totals["tabpfn"]["h3"] == {"LUT": 8800.0}
        assert rescored_totals(tmp_path / "missing") == {}
        out = tmp_path / "out"
        render_fronts(directory, out, cost_model="tabpfn", rescore=rescore)
        numbers = json.loads((out / "fronts_outcome.json").read_text())
        assert numbers["unconverted"] == 2  # h4 and h6 were not re-scored
        assert numbers["stages"]["1"]["arms"][A]["median_lut"] == 2200.0
        assert numbers["reference_lut"] == 8800.0

    def test_legacy_directories(self, tmp_path: Path) -> None:
        random_dir = write_training_dir(
            tmp_path / "groundtruth",
            [training_row("r1", 1000.0, 0.3), training_row("r2", 3000.0, 0.5)],
            epochs=10,
        )
        front_dir = write_training_dir(
            tmp_path / "groundtruth_front",
            [training_row("f1", 2000.0, 0.6), training_row("r2", 3000.0, 0.5)],
            epochs=10,
            records="/ci/nas_artifacts/export/nsga2_graded/samples.jsonl",
        )
        data = legacy_front_training(random_dir, front_dir)
        assert [s.label for s in data.stages] == ["groundtruth (10 epochs)"]
        assert data.arms == ["nsga2_graded", BASELINE_ARM]
        assert data.arms_of(next(r for r in data.stages[0].rows if r["hash"] == "r2")) == [
            "nsga2_graded",
            BASELINE_ARM,
        ]
        outcome = outcome_by_stage(data, reference_lut=4000.0)
        arms = outcome["stages"]["groundtruth"]["arms"]
        assert arms["nsga2_graded"]["max_acc"] == 60.0 and arms[BASELINE_ARM]["n"] == 2
        # Training seconds of old rows come from the training result itself.
        assert arms[BASELINE_ARM]["training_gpu_hours"] == pytest.approx(0.2)
        assert legacy_front_training(None, front_dir, "front").arms == ["front"]

    def test_render_all_and_styles(self, tmp_path: Path) -> None:
        directory = _output(tmp_path)
        out = tmp_path / "out"
        written = render_all(out, fronts=directory, budgets=[2000, 10000])
        combined = (out / "summary.md").read_text()
        assert "## Outcome per arm: train_fronts" in combined
        assert "best acc. ≤ 2k LUTs | best acc. ≤ 10k LUTs | HV |" in combined
        assert out / "fronts_outcome_stage2.png" in written
        # Without the search runs the compute of the arms is unknown, the training is not.
        assert "| n/a | n/a | 0.3 |" in combined
        styles = arm_styles([A, B, BASELINE_ARM])
        assert len({styles[A], styles[B], styles[BASELINE_ARM]}) == 3


@pytest.mark.util
def test_report_command(tmp_path: Path) -> None:
    """``finn nas report --fronts`` with the options of the outcome per arm."""
    directory = _output(tmp_path)
    searches = _search_dirs(tmp_path)
    out = tmp_path / "out"
    arguments = [str(out), "--fronts", str(directory), "--cost-model", "emp"]
    arguments += ["--lut-budgets", "4000,16000", "--reference-lut", "20000", "--floor-lut", "1000"]
    for search in searches:
        arguments += ["--search", str(search)]
    result = CliRunner().invoke(nas_report, arguments)
    assert result.exit_code == 0, result.output
    numbers = json.loads((out / "fronts_outcome.json").read_text())
    assert (numbers["cost_model"], numbers["reference_lut"], numbers["floor_lut"]) == (
        "emp",
        20000.0,
        1000.0,
    )
    assert list(numbers["stages"]["1"]["arms"][A]["best_within"]) == ["4000", "16000"]
    assert (out / "search_hypervolume.pdf").exists() and (out / "summary.md").exists()
    single = CliRunner().invoke(
        nas_report, [str(out), "--train-fidelity", str(directory / "stage1")]
    )
    assert single.exit_code == 2 and "two or more" in single.output
    bad = CliRunner().invoke(
        nas_report, [str(out), "--fronts", str(directory), "--lut-budgets", "x"]
    )
    assert bad.exit_code == 2 and "--lut-budgets" in bad.output
