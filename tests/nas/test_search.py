"""Tests of the NSGA-II search over genotypes and its experiment driver."""

from __future__ import annotations

import pytest

import json
import optuna
import random
import time
import torch
from click.testing import CliRunner
from pathlib import Path
from typing import TYPE_CHECKING, Any

from finn.interface.run_finn import nas_search
from finn.nas.config import FoldingSpec, OracleConfig
from finn.nas.data import ImageDataset
from finn.nas.evaluate import CandidateEvaluation, EvaluatorConfig
from finn.nas.experiments import ground_truth
from finn.nas.experiments import search as driver
from finn.nas.experiments.search import run_search
from finn.nas.result import EvalResult, FailureCategory
from finn.nas.search import (
    INFEASIBLE_VALUE,
    MISSING_PROXY_VALUE,
    VIOLATION_LEVELS,
    GenotypeNSGAIISampler,
    SearchConfig,
    constrained_dominates,
    hypervolume_2d,
    hypervolume_full,
    nondominated,
    objective_values,
    reference_point,
    violation_of,
)
from finn.nas.space import SearchSpace, SpaceConfig, count_params, genotype_hash, infer_shapes
from finn.nas.tasks import TASKS, Task
from finn.nas.train import TrainConfig, TrainResult

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    from finn.nas.space.genotype import Genotype

SMALL_SPACE = SpaceConfig(max_nodes=8, max_params=100_000)


def _evaluator_config(tmp_path: Path, **kwargs: Any) -> EvaluatorConfig:
    """Oracle settings of the real runs (cheap folding target, in-process pipeline)."""
    oracle = OracleConfig(
        fpga_part="xc7z020clg400-1",
        synth_clk_period_ns=10.0,
        folding=FoldingSpec(target_fps=100),
        isolation="inprocess",
        work_dir=str(tmp_path / "oracle"),
    )
    kwargs.setdefault("compute_proxies", False)
    return EvaluatorConfig(oracle=oracle, **kwargs)


@pytest.mark.util
class TestSearchConfig:
    """Configuration round trip and validation."""

    def test_round_trip(self) -> None:
        config = SearchConfig(
            algorithm="random", objectives=["LUT", "cycles"], feasibility="discard", seed=3
        )
        again = SearchConfig.from_dict(json.loads(json.dumps(config.to_dict())))
        assert again == config
        assert again.directions == ["minimize", "minimize"]
        assert SearchConfig().directions == ["maximize", "minimize", "minimize", "minimize"]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"objectives": ["LUT", "FF"]},
            {"objectives": []},
            {"objectives": ["LUT", "LUT"]},
            {"algorithm": "tpe"},
            {"feasibility": "ignore"},
            {"violation": "linear"},
            {"population_size": 1},
            {"mutation_prob": 1.5},
            {"quality": "accuracy"},
            {"quality": "proxy:"},
            {"quality": "train:0"},
            {"quality": "train:few"},
        ],
    )
    def test_rejects_bad_settings(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValueError):
            SearchConfig(**kwargs)


@pytest.mark.util
class TestViolation:
    """Graded violations follow the pipeline order; binary ones are all 1."""

    def test_graded_order(self) -> None:
        graded = SearchConfig(violation="graded")
        stages = [
            ("export", FailureCategory.EXPORT_FAILED),
            ("step_streamline", FailureCategory.FRONTEND_FAILED),
            ("step_create_dataflow_partition", FailureCategory.UNSUPPORTED_OP),
            ("folding", FailureCategory.FOLDING_INFEASIBLE),
            ("step_minimize_bit_width", FailureCategory.DATATYPE_UNSUPPORTED),
            ("estimate", FailureCategory.RESOURCE_BUDGET_EXCEEDED),
        ]
        violations = [violation_of(graded, EvalResult.failed(s, c)) for s, c in stages]
        assert violations == sorted(violations, reverse=True)
        assert len(set(violations)) == VIOLATION_LEVELS
        assert violations[0] == 1.0 and violations[-1] == pytest.approx(1 / VIOLATION_LEVELS)
        # the same stage is ranked equally regardless of category
        assert violation_of(
            graded, EvalResult.failed("step_tidy_up", FailureCategory.FRONTEND_FAILED)
        ) == violation_of(
            graded, EvalResult.failed("step_qonnx_to_finn", FailureCategory.FRONTEND_FAILED)
        )
        # transient failures and unknown stages are the worst
        assert violation_of(graded, EvalResult.failed("worker", FailureCategory.TIMEOUT)) == 1.0
        assert violation_of(graded, EvalResult.failed("???", FailureCategory.INTERNAL_ERROR)) == 1.0
        assert violation_of(graded, EvalResult(feasible=True)) == 0.0

    def test_post_estimate_violation_grows_with_the_miss(self) -> None:
        graded = SearchConfig(violation="graded")
        level = 1 / VIOLATION_LEVELS

        def over_budget(fit: float) -> float:
            result = EvalResult.failed("estimate", FailureCategory.RESOURCE_BUDGET_EXCEEDED)
            result.device_fit = {"LUT": fit, "BRAM_18K": 0.1}
            return violation_of(graded, result)

        def too_slow(cycles: int) -> float:
            result = EvalResult.failed("folding", FailureCategory.THROUGHPUT_TARGET_MISSED)
            result.max_cycles, result.target_cycles = cycles, 1000
            return violation_of(graded, result)

        for miss in (over_budget, too_slow):
            arg = (lambda f: f) if miss is over_budget else (lambda f: int(1000 * f))
            values = [miss(arg(f)) for f in (1.01, 1.5, 3.0, 10.0, 50.0)]
            assert values == sorted(values) and len(set(values[:4])) == 4
            assert level / 2 < values[0] < values[3] == pytest.approx(level) == values[4]
        # still below every candidate that failed an earlier stage
        assert over_budget(100.0) < violation_of(
            graded,
            EvalResult.failed("step_minimize_bit_width", FailureCategory.DATATYPE_UNSUPPORTED),
        )

    def test_binary(self) -> None:
        binary = SearchConfig(violation="binary")
        for stage, category in [
            ("export", FailureCategory.EXPORT_FAILED),
            ("estimate", FailureCategory.RESOURCE_BUDGET_EXCEEDED),
        ]:
            assert violation_of(binary, EvalResult.failed(stage, category)) == 1.0
        assert violation_of(binary, EvalResult(feasible=True)) == 0.0

    def test_objective_values_and_sentinels(self) -> None:
        config = SearchConfig(objectives=["proxy", "LUT", "BRAM", "cycles"])
        result = EvalResult(
            feasible=True, resources_total={"LUT": 10.0, "BRAM_18K": 2.0}, max_cycles=400
        )
        evaluation = CandidateEvaluation(
            genotype={}, hash="x", result=result, proxies={"scores": {"nwot": 5.5}, "errors": {}}
        )
        assert objective_values(config, evaluation) == [5.5, 10.0, 2.0, 400.0]
        evaluation.proxies = {"scores": {"nwot": float("nan")}, "errors": {"nwot": "boom"}}
        assert objective_values(config, evaluation) == [MISSING_PROXY_VALUE, 10.0, 2.0, 400.0]
        evaluation.result = EvalResult.failed("export", FailureCategory.EXPORT_FAILED)
        assert objective_values(config, evaluation) is None
        assert INFEASIBLE_VALUE["maximize"] < MISSING_PROXY_VALUE < 0 < INFEASIBLE_VALUE["minimize"]

    def test_quality_signals(self) -> None:
        result = EvalResult(feasible=True, resources_total={"LUT": 10.0})
        evaluation = CandidateEvaluation(
            genotype={},
            hash="x",
            result=result,
            proxies={"scores": {"synflow": 7.0}, "errors": {}},
            params=1234,
        )
        proxy = SearchConfig(objectives=["quality", "LUT"], quality="proxy:synflow")
        assert objective_values(proxy, evaluation) == [7.0, 10.0]
        assert proxy.needs_proxies and proxy.train_epochs == 0
        # the old objective name and the old proxy field keep working
        legacy = SearchConfig(objectives=["proxy", "LUT"], proxy="synflow")
        assert legacy.quality_spec == "proxy:synflow"
        assert objective_values(legacy, evaluation) == [7.0, 10.0]
        params = SearchConfig(objectives=["quality", "LUT"], quality="params")
        assert objective_values(params, evaluation) == [1234.0, 10.0]
        assert not params.needs_proxies
        train = SearchConfig(objectives=["quality", "LUT"], quality="train:3")
        assert train.train_epochs == 3 and not train.needs_proxies
        assert objective_values(train, evaluation) == [MISSING_PROXY_VALUE, 10.0]
        evaluation.training = {"best_val_acc": 0.42}
        assert objective_values(train, evaluation) == [0.42, 10.0]
        # a failed training has no accuracy, whatever its earlier epochs reached
        for failure in ({"error": "RuntimeError: boom"}, {"diverged": True}):
            evaluation.training = {"best_val_acc": 0.42, **failure}
            assert objective_values(train, evaluation) == [MISSING_PROXY_VALUE, 10.0]
        # one that was aborted at its time limit counts with the epochs it finished, if any
        aborted = {"error": "time limit of 5 s exceeded after 1 of 3 epochs", "timed_out": True}
        evaluation.training = {"best_val_acc": 0.42, **aborted}
        assert objective_values(train, evaluation) == [0.42, 10.0]
        evaluation.training = {"best_val_acc": float("nan"), **aborted}
        assert objective_values(train, evaluation) == [MISSING_PROXY_VALUE, 10.0]
        evaluation.training = {"best_val_acc": 0.42, "diverged": True, **aborted}
        assert objective_values(train, evaluation) == [MISSING_PROXY_VALUE, 10.0]
        evaluation.training = {"best_val_acc": 0.42}
        again = CandidateEvaluation.from_dict(json.loads(json.dumps(evaluation.to_dict())))
        assert again.training == {"best_val_acc": 0.42}
        # without a quality objective nothing is trained
        assert SearchConfig(objectives=["LUT", "BRAM"], quality="train:3").train_epochs == 0


@pytest.mark.util
class TestFrontAndHypervolume:
    """Non-dominated filter and hypervolume on hand-made points."""

    def test_nondominated(self) -> None:
        points = [[1, 5], [2, 2], [5, 1], [3, 3], [1, 5], [2, 2.5]]
        assert nondominated(points) == [0, 1, 2]
        assert nondominated([]) == []
        assert nondominated([[0, 0]]) == [0]

    def test_hypervolume_2d(self) -> None:
        reference = [10.0, 10.0]
        assert hypervolume_2d([[2, 2]], reference) == 64.0
        # a staircase: (2,8) (4,4) (8,2) plus dominated and out-of-box points
        points = [[2, 8], [4, 4], [8, 2], [5, 5], [12, 1], [1, 12]]
        expected = (10 - 2) * (10 - 8) + (10 - 4) * (8 - 4) + (10 - 8) * (4 - 2)
        assert hypervolume_2d(points, reference) == expected
        assert hypervolume_2d([], reference) == 0.0
        assert hypervolume_2d([[10, 1]], reference) == 0.0
        full = hypervolume_full(points, reference)
        assert full is None or full == pytest.approx(expected)

    def test_hypervolume_full_3d(self) -> None:
        volume = hypervolume_full([[1, 1, 1], [0, 2, 2]], [2.0, 2.0, 2.0])
        assert volume is None or volume == pytest.approx(1.0 + 0.0)  # second point: zero width

    def test_reference_point(self) -> None:
        assert reference_point([[-3.0, 100.0], [-1.0, 200.0]]) == pytest.approx([0.0, 220.0])
        assert reference_point([[-3.0, 100.0], [-MISSING_PROXY_VALUE, 50.0]]) == pytest.approx(
            [0.0, 110.0]
        )
        assert reference_point([]) == [1.0, 1.0]


def _stub_evaluation(genotype: Genotype) -> CandidateEvaluation:
    """Deterministic stand-in for the oracle: cost from the genotype, feasibility by a rule."""
    info = infer_shapes(genotype)
    params = count_params(genotype)
    nodes = len(info.nodes)
    kinds = [n["kind"] for _, n in _walk(genotype["body"])]
    if "relu_float" in kinds:
        result = EvalResult.failed(
            "step_create_dataflow_partition", FailureCategory.DATATYPE_UNSUPPORTED
        )
    elif params > 60_000:
        result = EvalResult.failed("estimate", FailureCategory.RESOURCE_BUDGET_EXCEEDED)
    else:
        result = EvalResult(
            feasible=True,
            resources_total={"LUT": float(params) / 10 + nodes, "BRAM_18K": 0.0},
            max_cycles=1000 // max(1, nodes),
            est_fps=1.0,
        )
    return CandidateEvaluation(
        genotype=genotype,
        hash=genotype_hash(genotype),
        result=result,
        proxies={"scores": {"nwot": float(nodes)}, "errors": {}},
        params=params,
        nodes=nodes,
        seconds=1.5,
    )


def _walk(
    node: dict[str, Any], path: tuple[int, ...] = ()
) -> Iterable[tuple[tuple[int, ...], dict[str, Any]]]:
    """Pre-order traversal of a body tree (local copy to keep the stub self-contained)."""
    yield path, node
    for index, child in enumerate(node.get("children", [])):
        yield from _walk(child, (*path, index))


class _StubEvaluator:
    """Replaces ``GenotypeEvaluator`` in the driver: no workers, no FINN, no torch."""

    calls: list[int] = []
    #: Order in which ``evaluate_stream`` hands out the results of a batch.
    order: str = "forward"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Accept and ignore the evaluator arguments."""

    def __enter__(self) -> _StubEvaluator:
        """No pool to start."""
        return self

    def __exit__(self, *exc: object) -> None:
        """No pool to stop."""

    def evaluate(
        self, genotypes: Iterable[Genotype], seeds: Sequence[int] | None = None
    ) -> list[CandidateEvaluation]:
        """Evaluate with the stub rule and remember the batch sizes."""
        genotypes = list(genotypes)
        assert seeds is None or len(seeds) == len(genotypes)
        self.calls.append(len(genotypes))
        return [_stub_evaluation(g) for g in genotypes]

    def evaluate_stream(
        self,
        genotypes: Iterable[Genotype],
        seeds: Sequence[int] | None = None,
        max_in_flight: int | None = None,
    ) -> Iterator[tuple[int, CandidateEvaluation]]:
        """Yield the stub results in the configured completion order."""
        genotypes = list(genotypes)
        assert seeds is None or len(seeds) == len(genotypes)
        assert max_in_flight is None or max_in_flight >= len(genotypes)
        self.calls.append(len(genotypes))
        indices = list(range(len(genotypes)))
        if self.order == "reverse":
            indices.reverse()
        elif self.order == "shuffled":
            random.Random(len(self.calls)).shuffle(indices)
        for index in indices:
            yield index, _stub_evaluation(genotypes[index])


@pytest.mark.util
class TestSearchLoopWithStub:
    """The whole loop on a real Optuna study with a stub oracle."""

    @pytest.fixture(autouse=True)
    def _stub(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _StubEvaluator.calls = []
        monkeypatch.setattr(_StubEvaluator, "order", "forward")
        monkeypatch.setattr(driver, "GenotypeEvaluator", _StubEvaluator)

    def _run(self, tmp_path: Path, **kwargs: Any) -> dict[str, Any]:
        config = SearchConfig(
            population_size=6,
            budget=kwargs.pop("budget", 24),
            objectives=["proxy", "LUT", "cycles"],
            mutation_prob=kwargs.pop("mutation_prob", 0.3),
            seed=kwargs.pop("seed", 1),
            **kwargs,
        )
        return run_search(
            SMALL_SPACE,
            _evaluator_config(tmp_path, compute_proxies=True),
            config,
            tmp_path / "run",
            n_workers=3,
        )

    def test_generations_children_and_front(self, tmp_path: Path) -> None:
        summary = self._run(tmp_path)
        assert summary["count"] == 24
        assert [g["trials"] for g in summary["generations"]] == [6, 6, 6, 6]
        assert summary["pareto_front_size"] >= 1
        assert len(summary["hypervolume"]["per_generation_2d"]) == 4
        assert summary["hypervolume"]["objectives_2d"] == ["proxy", "LUT"]
        history = summary["hypervolume"]["per_generation_2d"]
        assert history == sorted(history) and history[-1] > 0
        # one batch per generation, whatever the number of workers (duplicates are not sent)
        assert len(_StubEvaluator.calls) == 4 and all(c <= 6 for c in _StubEvaluator.calls)
        cost = summary["cost"]
        assert cost["trials"] == 24 and cost["evaluated"] == sum(_StubEvaluator.calls)
        assert cost["oracle_cpu_seconds"] == pytest.approx(1.5 * cost["evaluated"])
        assert cost["trained"] == 0 and cost["train_seconds"] == 0 and cost["train_device"] is None
        assert cost["wall_seconds"] > 0 and cost["n_workers"] == 3
        assert cost["pool_utilization"] == pytest.approx(
            cost["oracle_cpu_seconds"] / (3 * cost["wall_seconds"])
        )
        study = optuna.load_study(
            study_name=driver.STUDY_NAME,
            storage=optuna.storages.JournalStorage(
                optuna.storages.journal.JournalFileBackend(str(tmp_path / "run" / "study.journal"))
            ),
        )
        trials = study.get_trials(deepcopy=False)
        assert len(trials) == 24
        for trial in trials:
            assert trial.state == optuna.trial.TrialState.COMPLETE
            assert {"genotype", "hash", "generation", "feasible", "violation"} <= set(
                trial.user_attrs
            )
            assert trial.constraints == {"violation": trial.user_attrs["violation"]}
            assert (trial.user_attrs["violation"] == 0.0) == trial.user_attrs["feasible"]
        # later generations are bred from the parent population, not sampled afresh
        space = SearchSpace(SMALL_SPACE)
        rng = random.Random(1)
        fresh = {genotype_hash(space.sample(rng)) for _ in range(24)}
        later = [t for t in trials if t.user_attrs["generation"] > 0]
        assert later and sum(t.user_attrs["hash"] in fresh for t in later) < len(later)
        sampler = study.sampler
        assert isinstance(sampler, optuna.samplers.BaseSampler)

    def test_propose_breeds_from_parents(self, tmp_path: Path) -> None:
        space = SearchSpace(SMALL_SPACE)
        config = SearchConfig(population_size=4, objectives=["LUT", "cycles"], seed=5)
        sampler = GenotypeNSGAIISampler(space, config)
        study = optuna.create_study(directions=config.directions, sampler=sampler)
        rng = random.Random(0)
        parents = []
        for _ in range(4):
            trial = study.ask()
            genotype = space.sample(rng)
            assert sampler.generation_of(study, trial) == 0
            assert sampler.propose(study, trial)  # a fresh sample in generation 0
            trial.set_user_attr("genotype", genotype)
            trial.set_constraint("violation", 0.0)
            study.tell(trial, [float(count_params(genotype)), 1.0])
            parents.append(genotype)
        trial = study.ask()
        assert sampler.generation_of(study, trial) == 1
        assert len(sampler.get_parent_population(study, 1)) == 4
        children = [sampler.propose(study, trial) for _ in range(10)]
        parent_hashes = {genotype_hash(p) for p in parents}
        assert all(genotype_hash(c) not in parent_hashes for c in children)
        for child in children:
            space.validate(child)

    def test_constrained_dominance(self, tmp_path: Path) -> None:
        study = optuna.create_study(directions=["maximize", "minimize"])

        def make(values: list[float], violation: float) -> optuna.trial.FrozenTrial:
            trial = study.ask()
            trial.set_constraint("violation", violation)
            study.tell(trial, values)
            return study.get_trials(deepcopy=False)[-1]

        feasible_good = make([5.0, 1.0], 0.0)
        feasible_bad = make([4.0, 2.0], 0.0)
        feasible_other = make([6.0, 3.0], 0.0)
        nearly = make([-1e9, 1e9], 0.2)
        far = make([-1e9, 1e9], 1.0)
        d = study.directions
        assert constrained_dominates(feasible_good, feasible_bad, d)
        assert not constrained_dominates(feasible_bad, feasible_good, d)
        assert not constrained_dominates(feasible_good, feasible_other, d)
        assert constrained_dominates(feasible_bad, nearly, d)
        assert constrained_dominates(nearly, far, d)
        assert not constrained_dominates(far, nearly, d)
        assert not constrained_dominates(far, far, d)

    def test_discard_fails_infeasible_trials(self, tmp_path: Path) -> None:
        summary = self._run(tmp_path, feasibility="discard", budget=18)
        assert summary["count"] == 18
        records = driver.read_records(tmp_path / "run" / driver.RECORDS_FILE)
        infeasible = [r for r in records if not r.result.feasible]
        assert infeasible and all(r.meta["values"] is None for r in infeasible)
        study = optuna.load_study(
            study_name=driver.STUDY_NAME,
            storage=optuna.storages.JournalStorage(
                optuna.storages.journal.JournalFileBackend(str(tmp_path / "run" / "study.journal"))
            ),
        )
        states = {t.number: t.state for t in study.get_trials(deepcopy=False)}
        for record in records:
            expected = (
                optuna.trial.TrialState.COMPLETE
                if record.result.feasible
                else optuna.trial.TrialState.FAIL
            )
            assert states[record.meta["trial"]] == expected
        # generations only count completed trials, so they are longer than the population
        assert sum(g["trials"] for g in summary["generations"]) == 18
        assert summary["generations"][0]["trials"] > 6
        # every batch asks for exactly the completed trials its generation still lacks
        generation, filled, position = 0, 0, 0
        expected: list[int] = []
        while position < len(records):
            batch = records[position : position + 6 - filled]
            expected += [generation] * len(batch)
            filled += sum(r.result.feasible for r in batch)
            position += len(batch)
            if filled == 6:
                generation, filled = generation + 1, 0
        assert [r.meta["generation"] for r in records] == expected

    def test_seeded_generation_zero(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        import finn.nas.space as space_module

        search_space = SearchSpace(SMALL_SPACE)
        rng = random.Random(99)
        members = {f"member{i}": search_space.sample(rng) for i in range(2)}
        outsider = space_module.seed_genotypes()["cnv_like"]
        with pytest.raises(space_module.InvalidGenotypeError):
            search_space.validate(outsider)
        monkeypatch.setattr(
            space_module, "seed_genotypes", lambda task="cifar10": {"big": outsider, **members}
        )
        plain = tmp_path / "plain"
        seeded = tmp_path / "seeded"
        self._run(plain, budget=12)
        self._run(seeded, budget=12, seeded=True)

        def first_generation(run: Path) -> list[CandidateEvaluation]:
            lines = (run / "run" / driver.RECORDS_FILE).read_text().splitlines()
            records = [CandidateEvaluation.from_dict(json.loads(line)) for line in lines]
            return sorted(records, key=lambda r: r.meta["trial"])[:6]

        unseeded, with_seeds = first_generation(plain), first_generation(seeded)
        # the seeds that are members of the space lead generation 0, in their order
        assert [r.genotype for r in with_seeds[:2]] == list(members.values())
        assert [r.meta.get("seed_architecture") for r in with_seeds] == [
            "member0",
            "member1",
            None,
            None,
            None,
            None,
        ]
        # the other trials of generation 0 are the unseeded run's samples
        assert [r.genotype for r in with_seeds[2:]] == [r.genotype for r in unseeded[2:]]
        assert all("seed_architecture" not in r.meta for r in unseeded)
        with pytest.raises(ValueError, match="seeded"):
            SearchConfig(algorithm="random", seeded=True)

    def test_random_baseline(self, tmp_path: Path) -> None:
        summary = self._run(tmp_path, algorithm="random", budget=12)
        assert summary["count"] == 12
        assert [g["trials"] for g in summary["generations"]] == [6, 6]
        assert summary["pareto_front_size"] >= 1

    def test_resume_and_duplicates(self, tmp_path: Path) -> None:
        first = self._run(tmp_path, budget=12, mutation_prob=0.0)
        assert first["count"] == 12
        second = self._run(tmp_path, budget=24, mutation_prob=0.0)
        assert second["count"] == 24
        records = driver.read_records(tmp_path / "run" / driver.RECORDS_FILE)
        assert [r.meta["trial"] for r in records] == list(range(24))
        assert [g["trials"] for g in second["generations"]] == [6, 6, 6, 6]
        # a repeated genotype copies the earlier verdict instead of being evaluated again
        hashes = [r.hash for r in records]
        duplicates = [r for r in records if "duplicate_of" in r.meta]
        assert len(duplicates) == len(hashes) - len(set(hashes))
        for record in duplicates:
            original = next(r for r in records if r.meta["trial"] == record.meta["duplicate_of"])
            assert original.hash == record.hash
            assert original.result.feasible == record.result.feasible
            assert record.meta["trial"] > original.meta["trial"]
        assert second["duplicates"] == len(duplicates)
        assert sum(_StubEvaluator.calls) == len(set(hashes))
        # the wall time adds up over the sessions of a run; the summary without the run has none
        assert second["cost"]["wall_seconds"] > first["cost"]["wall_seconds"] > 0
        third = self._run(tmp_path, budget=24, mutation_prob=0.0)
        assert third["cost"] == second["cost"]
        assert driver.cost_summary(records)["wall_seconds"] is None


@pytest.mark.util
class TestHeartbeat:
    """The status line of a generation in progress."""

    def test_lines(self) -> None:
        said: list[str] = []
        workers = {
            "running": 3,
            "queued": 10,
            "longest_running_s": 412.4,
            "timeouts": 1,
            "deaths": 0,
        }
        beat = driver.Heartbeat(said.append, lambda: workers, interval_s=0, train_limit_s=10)
        assert beat.line() is None
        beat.begin(14, 50)
        beat.oracle_result()
        assert beat.line() == (
            "generation 14 in progress: 1/50 oracle results, 0 trained; workers: 3 running "
            "(longest for 412 s), 10 queued, 1 killed at the deadline, 0 died so far; "
            "main process: waiting for oracle results"
        )
        beat.training_started(687, "ab" * 32)
        line = beat.line()
        assert line is not None and "over its limit" not in line
        assert line.endswith("main process: training trial 687 (abababababababab) for 0 s")
        assert not beat._overdue()  # noqa: SLF001
        # a training that does not stop at its limit is reported, its traceback dumped once
        beat._training = (687, "ab" * 32, time.monotonic() - 400.0)  # noqa: SLF001
        line = beat.line()
        assert line is not None and line.endswith("for 400 s, over its limit of 10 s")
        assert beat._overdue() and not beat._overdue()  # noqa: SLF001
        beat.training_finished()
        line = beat.line()
        assert line is not None and "1 trained" in line and "waiting for oracle results" in line
        beat.end()
        assert beat.line() is None and said == []
        beat.close()

    def test_thread_reports_until_closed(self) -> None:
        said: list[str] = []
        beat = driver.Heartbeat(said.append, None, interval_s=0.01)
        beat.begin(0, 4)
        time.sleep(0.3)
        beat.end()
        count = len(said)
        assert count >= 2 and all(m.startswith("generation 0 in progress: 0/4") for m in said)
        time.sleep(0.1)
        assert len(said) <= count + 1  # nothing between two generations
        beat.begin(1, 2)
        time.sleep(0.2)
        beat.close()
        assert any(m.startswith("generation 1 in progress: 0/2") for m in said)
        count = len(said)
        time.sleep(0.1)
        assert len(said) == count


TINY_SPACE = SpaceConfig(task="synthetic", input_shape=(3, 8, 8), num_classes=2, max_nodes=6)


def _synthetic_dataset(shape: tuple[int, int, int] = (3, 8, 8)) -> ImageDataset:
    """Two classes of 64 dark resp. bright noise images, small enough for the CPU."""
    generator = torch.Generator().manual_seed(0)
    labels = torch.arange(64) % 2
    images = torch.where(labels == 0, 40, 200)[:, None, None, None] + torch.randint(
        -20, 21, (64, *shape), generator=generator
    )
    images = images.clamp(0, 255).to(torch.uint8)
    return ImageDataset(images, labels, images[:16], labels[:16], images[:16], labels[:16], 2)


def _fake_accuracy(genotype: Genotype) -> float:
    """A deterministic "accuracy" in (0, 1) that differs between genotypes."""
    return (int(genotype_hash(genotype)[:8], 16) % 9973 + 1) / 9975


@pytest.mark.util
class TestTrainingGuidedSearch:
    """``quality = train:<epochs>``: the loop with a stub oracle and a stub or tiny training."""

    @pytest.fixture(autouse=True)
    def _stub(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _StubEvaluator.calls = []
        monkeypatch.setattr(_StubEvaluator, "order", "forward")
        monkeypatch.setattr(driver, "GenotypeEvaluator", _StubEvaluator)
        self.trained: list[tuple[str, int, TrainConfig]] = []
        self.failing: set[str] = set()
        self.diverging: set[str] = set()
        self.timing_out: set[str] = set()
        self.train_seconds = 0.0

        def fake_train(
            genotype: Genotype, dataset: Any, config: TrainConfig, device: Any, seed: int
        ) -> TrainResult:
            ghash = genotype_hash(genotype)
            self.trained.append((ghash, seed, config))
            if ghash in self.failing:
                raise RuntimeError("out of memory")
            accuracy = _fake_accuracy(genotype)
            time.sleep(self.train_seconds)
            if ghash in self.timing_out:
                return TrainResult(
                    val_acc=[accuracy / 2],
                    best_val_acc=accuracy / 2,
                    final_val_acc=accuracy / 2,
                    epochs_run=1,
                    seconds=0.25,
                    error=f"time limit of {config.max_seconds:.0f} s exceeded after 1 of 2 epochs",
                    timed_out=True,
                )
            return TrainResult(
                val_acc=[accuracy / 2, accuracy],
                best_val_acc=accuracy,
                final_val_acc=accuracy,
                epochs_run=config.epochs,
                seconds=0.25,
                diverged=ghash in self.diverging,
            )

        self.fake_train = fake_train
        monkeypatch.setattr(ground_truth, "train_genotype", fake_train)

    #: Arguments of ``_run`` that go to ``run_search`` instead of the ``SearchConfig``.
    RUN_OPTIONS = ("train_max_seconds", "heartbeat_s", "progress", "checkpoint_dir")

    def _run(self, tmp_path: Path, name: str = "run", **kwargs: Any) -> dict[str, Any]:
        run_kwargs = {key: kwargs.pop(key) for key in list(kwargs) if key in self.RUN_OPTIONS}
        config = SearchConfig(
            population_size=6,
            budget=kwargs.pop("budget", 24),
            objectives=["quality", "LUT", "BRAM"],
            quality=kwargs.pop("quality", "train:2"),
            mutation_prob=kwargs.pop("mutation_prob", 0.3),
            seed=kwargs.pop("seed", 1),
            **kwargs,
        )
        return run_search(
            SMALL_SPACE,
            _evaluator_config(tmp_path),
            config,
            tmp_path / name,
            n_workers=3,
            train_dataset=_synthetic_dataset((3, 32, 32)),
            train_device="cpu",
            **run_kwargs,
        )

    def _records(self, tmp_path: Path, name: str = "run") -> list[CandidateEvaluation]:
        return driver.read_records(tmp_path / name / driver.RECORDS_FILE)

    def test_accuracy_reaches_optuna_and_infeasible_are_untrained(self, tmp_path: Path) -> None:
        summary = self._run(tmp_path)
        records = self._records(tmp_path)
        feasible = [r for r in records if r.result.feasible]
        infeasible = [r for r in records if not r.result.feasible]
        assert feasible and infeasible
        assert all(r.training is None for r in infeasible)
        study = optuna.load_study(
            study_name=driver.STUDY_NAME,
            storage=optuna.storages.JournalStorage(
                optuna.storages.journal.JournalFileBackend(str(tmp_path / "run" / "study.journal"))
            ),
        )
        trials = {t.number: t for t in study.get_trials(deepcopy=False)}
        for record in feasible:
            accuracy = _fake_accuracy(record.genotype)
            assert record.training is not None and record.training["val_acc"][-1] == accuracy
            assert record.meta["values"][0] == accuracy
            trial = trials[record.meta["trial"]]
            assert trial.values[0] == accuracy and trial.user_attrs["val_acc"] == accuracy
        # each feasible genotype is trained once, with the seed of its (first) trial and the
        # recipe of the task for the configured number of epochs
        first = {}
        for record in feasible:
            first.setdefault(record.hash, record.meta["trial"])
        assert sorted(h for h, _, _ in self.trained) == sorted(first)
        for ghash, seed, config in self.trained:
            assert seed == 1 * 100003 + first[ghash] == config.seed
            assert config.epochs == 2 and config.max_seconds == 1800.0
        assert all(entry["val_acc"] == entry["values"][0] for entry in summary["pareto_front"])
        cost = summary["cost"]
        assert cost["trained"] == len(self.trained) and cost["train_failed"] == 0
        assert cost["train_seconds"] == pytest.approx(0.25 * len(self.trained))
        assert cost["train_device"] == cost["train_device_name"] == "cpu"
        config = json.loads((tmp_path / "run" / driver.CONFIG_FILE).read_text())
        assert config["train"]["epochs"] == 2 and config["train_device"] == "cpu"
        assert config["train"]["max_seconds"] == 1800.0
        assert cost["train_timed_out"] == 0

    def test_failed_training_keeps_feasibility(self, tmp_path: Path) -> None:
        self._run(tmp_path, name="probe", budget=12)
        feasible = [r.hash for r in self._records(tmp_path, "probe") if r.result.feasible]
        distinct = list(dict.fromkeys(feasible))
        assert len(distinct) >= 2
        self.failing, self.diverging = {distinct[0]}, {distinct[-1]}
        self.trained.clear()
        summary = self._run(tmp_path, budget=12)
        records = self._records(tmp_path)
        for record in records:
            if record.hash not in self.failing | self.diverging:
                continue
            assert record.result.feasible and record.meta["feasible"]
            assert record.meta["violation"] == 0.0
            assert record.meta["values"][0] == MISSING_PROXY_VALUE
            assert record.meta["values"][1] == record.result.resources_total["LUT"]
            assert record.training is not None
            if record.hash in self.failing:
                assert record.training["error"] == "RuntimeError: out of memory"
            else:
                assert record.training["diverged"] is True
        assert summary["feasible"] == len(feasible)
        assert summary["cost"]["train_failed"] == 2
        assert summary["cost"]["trained"] == len(distinct)

    @pytest.mark.parametrize("feasibility", ["constraint", "discard"])
    def test_completion_order_does_not_matter(self, tmp_path: Path, feasibility: str) -> None:
        results = {}
        for order in ("forward", "reverse", "shuffled"):
            _StubEvaluator.order = order
            self._run(tmp_path, name=order, feasibility=feasibility)
            results[order] = [
                (r.meta["trial"], r.hash, r.meta["values"], r.meta["generation"], r.training)
                for r in self._records(tmp_path, order)
            ]
            assert [entry[0] for entry in results[order]] == sorted(
                entry[0] for entry in results[order]
            )
        assert results["forward"] == results["reverse"] == results["shuffled"]

    def test_resume_and_duplicates_reuse_the_training(self, tmp_path: Path) -> None:
        first = self._run(tmp_path, budget=12, mutation_prob=0.0)
        trained_first = len(self.trained)
        assert first["cost"]["trained"] == trained_first > 0
        second = self._run(tmp_path, budget=24, mutation_prob=0.0)
        records = self._records(tmp_path)
        assert [r.meta["trial"] for r in records] == list(range(24))
        duplicates = [r for r in records if "duplicate_of" in r.meta]
        assert duplicates and any(r.result.feasible for r in duplicates)
        for record in duplicates:
            original = next(r for r in records if r.meta["trial"] == record.meta["duplicate_of"])
            assert record.training == original.training
            assert record.meta["values"] == original.meta["values"]
        # nothing is trained twice, neither within a session nor after the resume
        hashes = [h for h, _, _ in self.trained]
        assert len(hashes) == len(set(hashes)) == second["cost"]["trained"]
        assert set(hashes) == {r.hash for r in records if r.result.feasible}
        assert second["cost"]["train_seconds"] == pytest.approx(0.25 * len(hashes))

    def test_training_aborted_at_the_time_limit(self, tmp_path: Path) -> None:
        self._run(tmp_path, name="probe", budget=12)
        feasible = [r.hash for r in self._records(tmp_path, "probe") if r.result.feasible]
        distinct = list(dict.fromkeys(feasible))
        self.timing_out = {distinct[0]}
        self.trained.clear()
        summary = self._run(tmp_path, budget=12, train_max_seconds=40)
        assert all(config.max_seconds == 40 for _, _, config in self.trained)
        records = [r for r in self._records(tmp_path) if r.hash == distinct[0]]
        assert records
        for record in records:
            # feasible, with the accuracy of the epoch that finished as its quality
            assert record.result.feasible and record.meta["violation"] == 0.0
            assert record.training is not None and record.training["timed_out"] is True
            assert record.training["error"] == "time limit of 40 s exceeded after 1 of 2 epochs"
            assert record.meta["values"][0] == _fake_accuracy(record.genotype) / 2
        assert summary["cost"]["train_failed"] == 1 == summary["cost"]["train_timed_out"]
        assert summary["feasible"] == len(feasible)
        # no limit: the recipe carries none
        self.trained.clear()
        self._run(tmp_path, name="unlimited", budget=6, train_max_seconds=0)
        assert self.trained and all(config.max_seconds is None for _, _, config in self.trained)

    def test_heartbeat_reports_the_generation_in_progress(self, tmp_path: Path) -> None:
        self.train_seconds = 0.05
        messages: list[str] = []
        self._run(tmp_path, budget=12, heartbeat_s=0.02, progress=messages.append)
        beats = [m for m in messages if "in progress" in m]
        assert beats and all(m.startswith(("generation 0 in", "generation 1 in")) for m in beats)
        assert all("oracle results" in m and "trained" in m for m in beats)
        training = [m for m in beats if "main process: training trial" in m]
        assert training and all(" for " in m for m in training)
        # the summary lines of the generations are still there, after the beats of each
        done = [i for i, m in enumerate(messages) if "trials," in m and "in progress" not in m]
        assert len(done) == 2
        assert all("generation 1 in" not in m for m in messages[: done[0]])

    def test_dataset_is_required(self, tmp_path: Path) -> None:
        config = SearchConfig(objectives=["quality", "LUT"], quality="train:1")
        with pytest.raises(ValueError, match="dataset"):
            run_search(SMALL_SPACE, _evaluator_config(tmp_path), config, tmp_path / "run")


@pytest.mark.util
class TestTinyTrainingInTheLoop:
    """The real training function on a synthetic task (CPU), the oracle still a stub."""

    def test_training_with_the_recipe_of_the_task(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _StubEvaluator.calls = []
        monkeypatch.setattr(_StubEvaluator, "order", "reverse")
        monkeypatch.setattr(driver, "GenotypeEvaluator", _StubEvaluator)
        task = Task(
            name="synthetic",
            input_shape=(3, 8, 8),
            num_classes=2,
            loader=lambda root, device="cpu": _synthetic_dataset().to(device),
            train_defaults={"batch_size": 16, "augment": False},
        )
        monkeypatch.setitem(TASKS, "synthetic", task)
        config = SearchConfig(
            population_size=4, budget=8, objectives=["quality", "LUT"], quality="train:1", seed=2
        )
        summary = run_search(
            TINY_SPACE,
            _evaluator_config(tmp_path),
            config,
            tmp_path / "run",
            n_workers=0,
            train_dataset=task.load("unused"),
        )
        recipe = json.loads((tmp_path / "run" / driver.CONFIG_FILE).read_text())["train"]
        assert (recipe["epochs"], recipe["batch_size"], recipe["augment"]) == (1, 16, False)
        records = driver.read_records(tmp_path / "run" / driver.RECORDS_FILE)
        trained = [r for r in records if r.training is not None]
        assert trained and summary["cost"]["trained"] >= 1
        assert summary["cost"]["train_device"] == "cpu" and summary["cost"]["train_seconds"] > 0
        for record in trained:
            assert record.result.feasible
            if record.training["error"] is None and not record.training["diverged"]:
                assert record.training["epochs_run"] == 1 and len(record.training["val_acc"]) == 1
                assert record.meta["values"][0] == record.training["best_val_acc"]
                assert 0.0 <= record.meta["values"][0] <= 1.0
            else:
                assert record.meta["values"][0] == MISSING_PROXY_VALUE
        assert any(r.training["error"] is None for r in trained)
        # the same run again gives the same accuracies: seeds derive from the trial number
        again = run_search(
            TINY_SPACE,
            _evaluator_config(tmp_path),
            config,
            tmp_path / "again",
            n_workers=0,
            train_dataset=task.load("unused"),
        )
        assert [e["values"] for e in again["pareto_front"]] == [
            e["values"] for e in summary["pareto_front"]
        ]


@pytest.mark.util
class TestSearchCommandArguments:
    """Argument handling of ``finn nas search`` that happens before FINN is prepared."""

    BASE = ("--fpga-part", "xc7z020clg400-1", "--target-fps", "100")

    def test_help_lists_the_training_options(self) -> None:
        result = CliRunner().invoke(nas_search, ["--help"])
        assert result.exit_code == 0
        assert "--train-device" in result.output and "train:<epochs>" in result.output

    def test_train_quality_needs_the_dataset(self, tmp_path: Path) -> None:
        args = [*self.BASE, "--quality", "train:3", "--objectives", "quality,LUT", str(tmp_path)]
        result = CliRunner().invoke(nas_search, args)
        assert result.exit_code == 2
        assert "train:<epochs> quality signal needs --data-root" in result.output

    def test_proxy_quality_needs_proxies(self, tmp_path: Path) -> None:
        # the defaults (proxy objective, proxies on) still ask for the data root
        result = CliRunner().invoke(nas_search, [*self.BASE, str(tmp_path)])
        assert result.exit_code == 2 and "--proxies needs --data-root" in result.output
        result = CliRunner().invoke(nas_search, [*self.BASE, "--no-proxies", str(tmp_path)])
        assert result.exit_code == 2 and "proxy quality objective needs --proxies" in result.output


@pytest.mark.fpgadataflow
@pytest.mark.slow
class TestSearchWithOracle:
    """Small real runs through the oracle for each feedback variant."""

    @pytest.mark.parametrize(
        ("algorithm", "feasibility"),
        [("nsga2", "constraint"), ("nsga2", "discard"), ("random", "constraint")],
    )
    def test_small_run(self, tmp_path: Path, algorithm: str, feasibility: str) -> None:
        config = SearchConfig(
            algorithm=algorithm,  # type: ignore[arg-type]
            population_size=8,
            budget=24,
            objectives=["LUT", "cycles"],
            feasibility=feasibility,  # type: ignore[arg-type]
            violation="graded",
            seed=0,
        )
        out = tmp_path / "run"
        summary = run_search(SMALL_SPACE, _evaluator_config(tmp_path), config, out, n_workers=2)
        records = driver.read_records(out / driver.RECORDS_FILE)
        assert len(records) == 24 == summary["count"]
        if feasibility == "constraint":
            assert [g["trials"] for g in summary["generations"]] == [8, 8, 8]
        else:
            # only feasible trials fill a generation, so generations are longer
            assert sum(g["trials"] for g in summary["generations"]) == 24
            assert summary["generations"][0]["trials"] >= 8
        assert summary["feasible"] >= 1 and summary["pareto_front_size"] >= 1
        assert (out / driver.SUMMARY_FILE).exists() and (out / driver.CONFIG_FILE).exists()
        for entry in summary["pareto_front"]:
            assert entry["resources"]["LUT"] > 0 and entry["values"][0] == entry["resources"]["LUT"]

    def test_training_guided_run(self, tmp_path: Path) -> None:
        """``train:1`` through the real oracle and the real training on a tiny dataset."""
        config = SearchConfig(
            population_size=6,
            budget=12,
            objectives=["quality", "LUT", "BRAM"],
            quality="train:1",
            seed=0,
        )
        out = tmp_path / "run"
        summary = run_search(
            SMALL_SPACE,
            _evaluator_config(tmp_path),
            config,
            out,
            n_workers=1,  # the calling process trains while the worker evaluates
            train_dataset=_synthetic_dataset((3, 32, 32)),
            train_device="cpu",
        )
        records = driver.read_records(out / driver.RECORDS_FILE)
        assert len(records) == 12 == summary["count"]
        assert [r.meta["trial"] for r in records] == list(range(12))
        assert summary["feasible"] >= 1
        for record in records:
            if not record.result.feasible:
                assert record.training is None
                continue
            assert record.training is not None
            if record.training["error"] is None and not record.training["diverged"]:
                assert record.training["epochs_run"] == 1
                assert record.meta["values"][0] == record.training["best_val_acc"]
            else:
                assert record.meta["values"][0] == MISSING_PROXY_VALUE
        cost = summary["cost"]
        assert cost["trained"] >= 1 and cost["train_seconds"] > 0
        assert cost["oracle_cpu_seconds"] > 0 and cost["wall_seconds"] > 0
        assert cost["train_device"] == "cpu" and cost["n_workers"] == 1
        assert 0 < cost["pool_utilization"] <= 1.0
