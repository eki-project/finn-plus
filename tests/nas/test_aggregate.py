"""Tests of the cross-seed aggregate report on synthetic result directories."""

from __future__ import annotations

import pytest

import json
from click.testing import CliRunner
from pathlib import Path
from typing import Any

from finn.interface.run_finn import nas_aggregate
from finn.nas.experiments.aggregate import (
    AggregateOptions,
    aggregate_proxies,
    aggregate_search,
    arm_order,
    band_over_seeds,
    canonical_arm,
    load_result,
    quantile,
    render_aggregate,
    spread,
)
from finn.nas.experiments.report_search import BASELINE_ARM, load_normalization
from finn.nas.search import SearchConfig
from tests.nas.synthetic_runs import (
    strip_new_fields,
    training_row,
    write_front_training,
    write_training_dir,
)
from tests.nas.test_report import make_groundtruth_dir, make_sampling_dir, make_search_dir

FIGURES = ("feasibility_per_generation", "cumulative_feasible", "hypervolume", "attainment")


def make_result(
    root: Path,
    name: str,
    seed: int,
    rates: list[float],
    fronts: str = "legacy",
    task: str | None = None,
) -> Path:
    """One pipeline's result directory in the layout of the CI (old directory names)."""
    directory = root / name
    make_sampling_dir(directory, n_feasible=4 + seed, n_infeasible=6).rename(directory / "sampling")
    for arm, config in (
        ("nsga2_graded", SearchConfig(population_size=4, budget=12, seed=seed)),
        ("random", SearchConfig(population_size=4, budget=12, seed=seed, algorithm="random")),
    ):
        search = make_search_dir(directory, arm, config, rates if arm != "random" else [0.25] * 3)
        if task is not None:
            raw = json.loads((search / "config.json").read_text())
            raw["space"] = {"task": task}
            (search / "config.json").write_text(json.dumps(raw))
    if seed == 0:
        # One seed as an older version wrote it: no cost models, no training field.
        for records in (
            directory / "sampling" / "samples.jsonl",
            *directory.glob("search_*/records.jsonl"),
        ):
            strip_new_fields(records)
    make_groundtruth_dir(directory, n=8, with_summary=True).rename(directory / "groundtruth")
    accuracy = 0.5 + 0.1 * seed
    if fronts == "legacy":
        write_training_dir(
            directory / "groundtruth_front",
            [training_row("f1", 1000.0, accuracy - 0.2), training_row("f2", 4000.0, accuracy)],
            epochs=10,
            records="/ci/export/nsga2_graded/samples.jsonl",
        )
    elif fronts == "stages":
        arm = ["nsga2_graded"]
        write_front_training(
            directory / "train_fronts",
            {
                1: [
                    training_row("f1", 1000.0, accuracy - 0.3, arm),
                    training_row("f2", 4000.0, accuracy - 0.1, arm),
                    training_row("b1", 2000.0, 0.2, [BASELINE_ARM]),
                ],
                2: [training_row("f2", 4000.0, accuracy, arm, stage=2, epochs=30, seconds=7200.0)],
            },
        )
    return directory


@pytest.mark.util
class TestHelpers:
    """Naming, ordering and the statistics over seeds."""

    def test_canonical_arm(self) -> None:
        assert canonical_arm("nsga2_graded", SearchConfig(proxy="synflow")) == "graded_synflow"
        assert canonical_arm("nsga2_binary", SearchConfig(proxy="nwot")) == "binary_nwot"
        assert canonical_arm("nsga2_discard", SearchConfig(quality="train:3")) == "discard_train3"
        assert canonical_arm("random", SearchConfig(quality="params")) == "random_params"
        assert canonical_arm("random") == "random_synflow"
        assert (
            canonical_arm("graded_synflow_emp", SearchConfig(proxy="nwot")) == "graded_synflow_emp"
        )
        order = arm_order(["zeta", BASELINE_ARM, "graded_params", "alpha", "graded_synflow"])
        assert order == ["graded_synflow", "graded_params", "alpha", "zeta", BASELINE_ARM]

    def test_band_over_seeds(self) -> None:
        band = band_over_seeds([[1.0, 2.0, 3.0], [3.0, 4.0], []])
        # Cut to the common length of the non-empty curves; the range over the seeds.
        assert band == {"seeds": 2, "median": [2.0, 3.0], "low": [1.0, 2.0], "high": [3.0, 4.0]}
        curves = [[float(v)] for v in (1, 2, 3, 4, 5)]
        assert band_over_seeds(curves, "iqr") == {
            "seeds": 5,
            "median": [3.0],
            "low": [2.0],
            "high": [4.0],
        }
        assert band_over_seeds([]) == {"seeds": 0, "median": [], "low": [], "high": []}
        assert quantile([1.0, 2.0], 0.25) == pytest.approx(1.25)
        assert quantile([5.0], 0.75) == 5.0 and quantile([], 0.5) != quantile([], 0.5)

    def test_spread(self) -> None:
        assert spread([0.5, 0.7], "rate") == "60.0 % [50.0, 70.0]"
        assert spread([30.0, 40.0, 60.0], "percent") == "40.0 % [30.0, 60.0]"
        assert spread([1382, 1386]) == "1,384 [1,382, 1,386]"
        assert spread([0.713, 0.727]) == "0.72 [0.713, 0.727]"
        assert spread([7]) == "7 [7, 7]"
        assert spread([None, float("nan")]) == "n/a" and spread([]) == "n/a"


@pytest.mark.util
class TestAggregate:
    """Loading result directories and the report over two seeds."""

    def _results(self, root: Path) -> list[tuple[str, Path]]:
        return [
            ("seed0", make_result(root, "p100_seed0", 0, [0.25, 0.5, 1.0])),
            ("seed1", make_result(root, "p101_seed1", 1, [0.5, 0.5, 1.0])),
        ]

    def test_load_result(self, tmp_path: Path) -> None:
        name, directory = self._results(tmp_path)[1]
        result = load_result(name, directory)
        # Old directory names are translated with the run's quality signal (nwot here).
        assert list(result.searches) == ["graded_nwot", "random_nwot"]
        assert (result.task, result.seed) == ("cifar10", 1)
        assert result.sampling is not None and len(result.sampling.records) == 11
        assert result.searches["graded_nwot"].records[0].genotype == {}  # read slim
        # Records of an older version (seed 0) load with the defaults of the newer fields.
        old = load_result(*self._results(tmp_path / "again")[0])
        row = json.loads((old.directory / "search_random" / "records.jsonl").open().readline())
        assert "training" not in row and "estimates" not in row["result"]
        assert old.searches["random_nwot"].records[0].result.cost_model == "analytical"
        assert old.searches["random_nwot"].summary["count"] == 12
        assert result.groundtruth is not None and result.groundtruth.summary["usable"] == 7
        # groundtruth/ + groundtruth_front/ of the first studies are one training stage.
        assert result.fronts is not None
        assert [s.label for s in result.fronts.stages] == ["groundtruth (10 epochs)"]
        assert result.fronts.arms == ["graded_nwot", BASELINE_ARM]
        # A rescore/ directory adds its totals to the records as further cost models.
        (directory / "rescore").mkdir()
        (directory / "rescore" / "rescored_tabpfn.jsonl").write_text(
            json.dumps({"hash": "hash0000", "total": {"LUT": 5.0}, "per_node": {}}) + "\n"
        )
        rescored = load_result(name, directory).searches["graded_nwot"].records
        assert rescored[0].result.estimates["tabpfn"] == {"total": {"LUT": 5.0}}
        assert "tabpfn" not in rescored[1].result.estimates
        empty = tmp_path / "empty"
        empty.mkdir()
        nothing = load_result("x", empty)
        assert not nothing.searches and nothing.fronts is None and nothing.task == "cifar10"

    def test_numbers(self, tmp_path: Path) -> None:
        results = [load_result(name, directory) for name, directory in self._results(tmp_path)]
        arms, normalization = aggregate_search(results, AggregateOptions())
        assert list(arms) == ["graded_nwot", "random_nwot"]
        graded = arms["graded_nwot"]
        # Seed 0: 2 + 2 + 4 feasible of 12 (trial 3 repeats trial 0); seed 1: 3 + 2 + 4.
        assert graded["feasibility_rate"] == pytest.approx([8 / 12, 9 / 12])
        assert graded["distinct_feasible"] == [7, 8] and graded["results"] == ["seed0", "seed1"]
        assert graded["feasibility_per_generation"] == {
            "seeds": 2,
            "median": pytest.approx([0.625, 0.5, 1.0]),
            "low": pytest.approx([0.5, 0.5, 1.0]),
            "high": pytest.approx([0.75, 0.5, 1.0]),
        }
        cumulative = graded["cumulative_feasible"]
        assert cumulative["median"][-1] == 7.5 and len(cumulative["median"]) == 12
        assert cumulative["low"][:4] == [1, 1, 1, 1] and cumulative["high"][:4] == [1, 2, 2, 2]
        hv = graded["hypervolume_per_generation"]
        assert len(hv["median"]) == 3 and hv["low"][-1] <= hv["median"][-1] <= hv["high"][-1] <= 1.0
        assert graded["hypervolume"] == pytest.approx([hv["low"][-1], hv["high"][-1]])
        # The seed with more feasible trials dominates at least as much of the same box.
        assert graded["hypervolume"][1] >= graded["hypervolume"][0] > 0.0
        assert all(
            0.0 < v3 <= v2 for v2, v3 in zip(graded["hypervolume"], graded["hypervolume_3d"])
        )
        # Bounds are fixed over both seeds and both arms.
        assert set(normalization.quality) == {"proxy:nwot"}
        assert 10**normalization.lut.lo == pytest.approx(1000.0)
        assert 10**normalization.lut.hi == pytest.approx(2100.0)
        # Attainment in the LUT/quality plane: the best surface reaches the best score of any
        # seed, the worst only what both seeds reached.
        surfaces = graded["attainment"]
        assert surfaces["best"][-1] == (2100.0, 411.0) and surfaces["worst"][0][0] == 1000.0
        assert surfaces["median"] == surfaces["best"]  # two seeds: reached by at least one
        proxies = aggregate_proxies(results)
        assert proxies["nwot"] == {"n": [7, 7], "spearman": [1.0, 1.0], "kendall": [1.0, 1.0]}
        assert "jacov" not in proxies  # never correlated (all NaN)

    def test_render(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        messages: list[str] = []
        written = render_aggregate(self._results(tmp_path), out, progress=messages.append)
        for name in (*FIGURES, "outcome_groundtruth_10epochs"):
            for suffix in (".pdf", ".png"):
                path = out / f"aggregate_cifar10_{name}{suffix}"
                assert path in written and path.stat().st_size > 0, path
        assert messages[0].startswith("loading seed0") and "task cifar10: 2 results" in messages
        table = (out / "aggregate_summary.md").read_text()
        assert "## Task cifar10" in table and "seed0 (seed 0), seed1 (seed 1)" in table
        graded = next(ln for ln in table.splitlines() if ln.startswith("| graded nwot | nwot |"))
        assert graded.startswith(
            "| graded nwot | nwot | 2 | 70.8 % [66.7, 75.0] | 100.0 % [100.0, 100.0] "
            "| 7.5 [7, 8] | 7.5 [7, 8] |"
        )
        assert "| random sampling | n/a | 2 | 42.7 % [40.0, 45.5] | n/a | 4.5 [4, 5] |" in table
        # Outcome of the first studies' layout: the front of the graded arm, 10 epochs.
        assert "### Outcome after training, groundtruth (10 epochs)" in table
        outcome = next(ln for ln in table.splitlines() if ln.startswith("| graded nwot | 2 | 2 "))
        # Two trained front members per seed (30/50 % and 40/60 %): n, median (the upper one
        # of two), maximum, then the best accuracy within 1k LUTs.
        assert outcome.startswith(
            "| graded nwot | 2 | 2 [2, 2] | 55.0 % [50.0, 60.0] | 55.0 % [50.0, 60.0] "
            "| 35.0 % [30.0, 40.0] |"
        )
        # The reference of the outcome hypervolume is the largest trained candidate of all seeds.
        assert "4,000 LUTs (the largest candidate of all series)" in table
        assert "| nwot | 2 | 7 [7, 7] | 1 [1, 1] | 1 [1, 1] |" in table
        assert "| synflow | 2 | 7 [7, 7] | -1 [-1, -1] | -1 [-1, -1] |" in table
        numbers = json.loads((out / "aggregate_summary.json").read_text())["cifar10"]
        assert numbers["arms"]["graded_nwot"]["feasibility_rate"] == pytest.approx([8 / 12, 9 / 12])
        stage = numbers["outcome"]["stages"]["groundtruth (10 epochs)"]
        assert stage["arms"]["graded_nwot"]["max_acc"] == pytest.approx([50.0, 60.0])
        assert stage["attainment"]["graded_nwot"]["worst"] == [[1000.0, 30.0], [4000.0, 50.0]]
        assert stage["attainment"]["graded_nwot"]["best"] == [[1000.0, 40.0], [4000.0, 60.0]]
        # The bounds are written for the single-run reports.
        bounds = load_normalization(out / "normalization.json", "cifar10")
        assert bounds is not None and set(bounds.quality) == {"proxy:nwot"}
        assert load_normalization(out / "normalization.json", "radioml") is None

    def test_stages_tasks_and_options(self, tmp_path: Path) -> None:
        results: list[Any] = [
            ("c0", make_result(tmp_path, "c0", 0, [0.25, 0.5], fronts="stages")),
            ("c1", make_result(tmp_path, "c1", 1, [0.5, 0.5], fronts="stages")),
            ("r0", make_result(tmp_path, "r0", 0, [0.5, 1.0], fronts="none", task="radioml")),
        ]
        out = tmp_path / "out"
        options = AggregateOptions(reference_lut=8000.0, budgets=[2000, 5000], band="iqr")
        written = render_aggregate(results, out, options)
        for task in ("cifar10", "radioml"):
            for name in FIGURES:
                assert out / f"aggregate_{task}_{name}.pdf" in written
        assert (out / "aggregate_cifar10_outcome_stage1_3epochs.png").exists()
        assert (out / "aggregate_cifar10_outcome_stage2_30epochs.png").exists()
        assert not list(out.glob("aggregate_radioml_outcome*"))
        table = (out / "aggregate_summary.md").read_text()
        cifar, radioml = table.split("## Task radioml")
        assert "c0 (seed 0), c1 (seed 1)" in cifar and "r0 (seed 0)" in radioml
        assert "### Outcome after training, stage 1 (3 epochs)" in cifar
        assert "### Outcome after training" not in radioml
        assert "best acc. ≤ 2k LUTs | best acc. ≤ 5k LUTs | HV |" in cifar
        stage2 = cifar.split("stage 2 (30 epochs)")[1]
        # One candidate per seed at 4000 LUTs with 50 % and 60 %: half of the box up to 8000
        # LUTs; two hours of training each on top of 0.2 h of stage 1.
        assert (
            "| graded nwot | 2 | 1 [1, 1] | 55.0 % [50.0, 60.0] | 55.0 % [50.0, 60.0] | n/a "
            "| 55.0 % [50.0, 60.0] | 0.275 [0.25, 0.3] |" in stage2
        )
        assert stage2.splitlines()[4].endswith("| 2.2 [2.2, 2.2] |")
        assert "8,000 LUTs (given explicitly)" in cifar
        assert "(upper bound: explicit)" in cifar
        baseline = next(ln for ln in cifar.splitlines() if ln.startswith("| random feasible |"))
        assert baseline.startswith("| random feasible | 2 | 1 [1, 1] | 20.0 % [20.0, 20.0] |")
        numbers = json.loads((out / "aggregate_summary.json").read_text())
        assert set(numbers) == {"cifar10", "radioml"} and numbers["radioml"]["outcome"] == {}
        assert list(json.loads((out / "normalization.json").read_text())) == ["cifar10", "radioml"]


@pytest.mark.util
class TestCommand:
    """``finn nas aggregate``."""

    def test_arguments(self, tmp_path: Path) -> None:
        assert "--result" in CliRunner().invoke(nas_aggregate, ["--help"]).output
        missing = CliRunner().invoke(nas_aggregate, [str(tmp_path / "out"), "--result", "nowhere"])
        assert missing.exit_code == 2 and "NAME=DIR" in missing.output
        twice = CliRunner().invoke(
            nas_aggregate,
            [str(tmp_path / "out"), "--result", f"a={tmp_path}", "--result", f"a={tmp_path}"],
        )
        assert twice.exit_code == 2 and "unique" in twice.output

    def test_run(self, tmp_path: Path) -> None:
        seed0 = make_result(tmp_path, "s0", 0, [0.25, 0.5])
        seed1 = make_result(tmp_path, "s1", 1, [0.5, 0.5])
        out = tmp_path / "out"
        result = CliRunner().invoke(
            nas_aggregate,
            [
                str(out),
                "--result",
                f"seed0={seed0}",
                "--result",
                f"seed1={seed1}",
                "--lut-budgets",
                "2000,4000",
                "--reference-lut",
                "8000",
            ],
        )
        assert result.exit_code == 0, result.output
        table = (out / "aggregate_summary.md").read_text()
        assert "best acc. \u2264 4k LUTs" in table and "8,000 LUTs (given explicitly)" in table
        assert (out / "aggregate_cifar10_attainment.pdf").exists()
