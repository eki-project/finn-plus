"""Tests of the post-search training of the fronts (selection, stages, reuse, resume)."""

from __future__ import annotations

import pytest

import json
import random
import torch
from click.testing import CliRunner
from pathlib import Path
from typing import Any

from finn.interface.run_finn import nas_train_fronts
from finn.nas.data import ImageDataset
from finn.nas.experiments.front_training import (
    BASELINE_ARM,
    REFERENCE_ARM,
    FrontTrainingConfig,
    collect_candidates,
    load_run,
    pareto_top,
    parse_run,
    run_front_training,
    stratified_top,
)
from finn.nas.experiments.ground_truth import GroundTruthConfig, select_candidates
from finn.nas.experiments.report import load_groundtruth
from finn.nas.experiments.sampling import read_records
from finn.nas.space import SearchSpace, SpaceConfig, count_params, genotype_hash, infer_shapes
from finn.nas.tasks import TASKS, Task, get_task
from finn.nas.train import TrainConfig, TrainResult
from tests.nas.synthetic_runs import evaluation as _evaluation
from tests.nas.synthetic_runs import front_records as _front_records
from tests.nas.synthetic_runs import stub_training as _stub
from tests.nas.synthetic_runs import write_run as _write_run


def _rows(directory: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (directory / "training.jsonl").open()]


@pytest.mark.util
class TestSelection:
    """Stage-2 and stage-3 selection rules on hand-made items."""

    def test_stratified_top_covers_the_cost_range(self) -> None:
        cheap = [(f"c{i}", 100.0 + i, 0.1 + 0.1 * i) for i in range(5)]
        large = [(f"l{i}", 5000.0 + i, 0.6 + 0.08 * i) for i in range(4)] + [("lmax", 10000.0, 0.5)]
        items = cheap + large
        # The four most accurate candidates are all large ...
        assert {h for h, _, _ in sorted(items, key=lambda t: -t[2])[:4]} == {"l1", "l2", "l3", "l0"}
        # ... two LUT bins give each half of the range its two best.
        assert stratified_top(items, 4, bins=2) == ["c4", "l3", "c3", "l2"]
        # An odd count: the last round takes the more accurate of the two candidates.
        assert stratified_top(items, 3, bins=2) == ["c4", "l3", "l2"]
        # One bin is plain top-k; a count that covers everything keeps the input order.
        assert set(stratified_top(items, 4, bins=1)) == {"l0", "l1", "l2", "l3"}
        assert stratified_top(items, 99, bins=2) == [h for h, _, _ in items]
        assert stratified_top(items, 0) == []

    def test_stratified_top_passes_unused_share_on(self) -> None:
        items = [("only", 100.0, 0.2)] + [(f"l{i}", 9000.0 + i, 0.5 + 0.01 * i) for i in range(9)]
        chosen = stratified_top(items, 4, bins=2)
        assert chosen == ["only", "l8", "l7", "l6"]
        # Deterministic under ties and independent of the input order.
        ties = [(f"t{i}", 100.0 * (i + 1), 0.5) for i in range(6)]
        assert stratified_top(ties, 3, bins=3) == stratified_top(ties[::-1], 3, bins=3)
        # Equal LUTs everywhere: no spread to stratify, the most accurate win.
        flat = [(f"f{i}", 500.0, 0.1 * i) for i in range(5)]
        assert stratified_top(flat, 2, bins=10) == ["f4", "f3"]

    def test_pareto_top(self) -> None:
        items = [
            ("a", 100.0, 0.5),
            ("b", 200.0, 0.6),
            ("c", 300.0, 0.55),  # dominated by b
            ("d", 400.0, 0.9),
            ("e", 150.0, 0.4),  # dominated by a
        ]
        assert pareto_top(items, 3) == ["a", "b", "d"]
        # Fewer than the front: its cheapest and its most accurate member stay.
        assert pareto_top(items, 2) == ["a", "d"]
        assert pareto_top(items, 1) == ["d"]
        # More than the front: the next layer (e, c) is thinned to its most accurate member.
        assert pareto_top(items, 4) == ["a", "b", "d", "c"]
        assert pareto_top(items, 10) == ["a", "b", "d", "e", "c"]
        assert pareto_top([], 3) == []


@pytest.mark.util
class TestCandidates:
    """Union of the fronts, arm membership, the baseline and old records."""

    def test_union_dedup_and_membership(self, tmp_path: Path) -> None:
        # Candidates 3 and 4 are on both fronts.
        graded = _write_run(tmp_path / "search_graded_synflow", _front_records(0, 6))
        binary = _write_run(
            tmp_path / "search_binary_synflow", _front_records(100, 5, shared=(3, 4))
        )
        runs = [load_run(graded), load_run(binary)]
        assert [r.name for r in runs] == ["graded_synflow", "binary_synflow"]
        assert [r.kind for r in runs] == ["search", "search"]
        candidates = collect_candidates(runs, FrontTrainingConfig())
        by_hash = {c.hash: c for c in candidates}
        assert len(candidates) == 6 + 3
        assert by_hash["h003"].arms == ["graded_synflow", "binary_synflow"]
        assert by_hash["h000"].arms == ["graded_synflow"]
        assert by_hash["h100"].arms == ["binary_synflow"]
        assert "h090" not in by_hash and "h091" not in by_hash  # dominated, infeasible
        # The limit of a smoke run caps every arm.
        limited = collect_candidates(runs, FrontTrainingConfig(limit=2))
        assert sum("graded_synflow" in c.arms for c in limited) == 2

    def test_seed_architectures_are_a_reference_arm(self, tmp_path: Path) -> None:
        records = _front_records(0, 6)
        records[2].meta["seed_architecture"] = "on_front"  # h002, a front member
        records[6].meta["seed_architecture"] = "dominated"  # h090, not on the front
        records[7].meta["seed_architecture"] = "failed"  # h091, no estimate
        run = load_run(_write_run(tmp_path / "search_graded_train3_seeded", records))
        by_hash = {c.hash: c for c in collect_candidates([run], FrontTrainingConfig(limit=1))}
        assert sorted(by_hash) == ["h000", "h002", "h090"]
        assert by_hash["h002"].arms == [REFERENCE_ARM]  # beyond the limit of the front
        assert by_hash["h090"].arms == [REFERENCE_ARM]
        candidates = collect_candidates([run], FrontTrainingConfig())
        assert {c.hash: c.arms for c in candidates if REFERENCE_ARM in c.arms} == {
            "h002": ["graded_train3_seeded", REFERENCE_ARM],
            "h090": [REFERENCE_ARM],
        }
        # Trained in every stage: stage 3 keeps the references next to its Pareto members.
        config = FrontTrainingConfig(epochs_all=1, epochs_top=2, top=2, epochs_final=3, final=1)
        calls: list[tuple[str, int, bool]] = []
        run_front_training([run.directory], tmp_path / "out", config, train_fn=_stub(calls))
        assert {"h002", "h090"} <= {c[0] for c in calls if c[1] == 2}
        assert {"h002", "h090"} <= {c[0] for c in calls if c[1] == 3}
        rows = {r["hash"]: r for r in _rows(tmp_path / "out" / "stage3")}
        assert rows["h090"]["arms"] == [REFERENCE_ARM]

    def test_front_recomputed_without_summary_and_old_schema(self, tmp_path: Path) -> None:
        with_summary = _write_run(tmp_path / "a" / "search_nsga2_graded", _front_records(0, 5))
        without = _write_run(
            tmp_path / "b" / "search_nsga2_graded",
            _front_records(0, 5),
            summary=False,
            old_schema=True,
        )
        row = json.loads((without / "records.jsonl").open().readline())
        assert "training" not in row and "estimates" not in row["result"]
        assert load_run(without).front == load_run(with_summary).front
        assert len(load_run(without).front) == 5
        candidates = collect_candidates([load_run(without)], FrontTrainingConfig())
        assert len(candidates) == 5 and all(c.inloop is None for c in candidates)
        assert candidates[0].record.result.cost_model == "analytical"

    def test_baseline_is_the_groundtruth_selection(self, tmp_path: Path) -> None:
        records = [_evaluation(i, 100.0 + i, float(i), i, feasible=i % 3 != 0) for i in range(30)]
        for record in records:
            record.meta = {"index": record.meta["trial"], "seed": 0}
        sampling = _write_run(tmp_path / "sampling", records, file_name="samples.jsonl")
        run = load_run(sampling)
        assert (run.name, run.kind, run.front) == (BASELINE_ARM, "sampling", [])
        candidates = collect_candidates([run], FrontTrainingConfig(baseline=7))
        expected = select_candidates(
            read_records(sampling / "samples.jsonl"), GroundTruthConfig(count=7)
        )
        assert [c.hash for c in candidates] == [r.hash for r in expected]
        assert all(c.arms == [BASELINE_ARM] for c in candidates)
        assert collect_candidates([run], FrontTrainingConfig(baseline=0)) == []
        # A candidate of the baseline that is also on a front belongs to both arms.
        search = _write_run(tmp_path / "search_x", [_evaluation(1, 101.0, 1.0, 0)])
        both = collect_candidates([load_run(search), run], FrontTrainingConfig(baseline=30))
        assert next(c for c in both if c.hash == "h001").arms == ["x", BASELINE_ARM]

    def test_parse_run(self, tmp_path: Path) -> None:
        assert parse_run("s0_graded=/some/dir") == ("s0_graded", Path("/some/dir"))
        assert parse_run(str(tmp_path)) == (None, tmp_path)
        assert parse_run(("arm", tmp_path)) == ("arm", tmp_path)
        named = _write_run(tmp_path / "search_a", _front_records(0, 2))
        assert load_run(named, "seed0_a").name == "seed0_a"
        with pytest.raises(ValueError, match="neither search records nor samples"):
            load_run(tmp_path)


@pytest.mark.util
class TestStages:
    """The driver with a stub training function."""

    def _inputs(self, root: Path) -> list[Path]:
        graded = _write_run(root / "search_graded_synflow", _front_records(0, 8))
        binary = _write_run(root / "search_binary_synflow", _front_records(105, 6, shared=(3, 4)))
        records = [_evaluation(200 + i, 150.0 * (i + 1), float(i), i) for i in range(12)]
        sampling = _write_run(root / "sampling", records, file_name="samples.jsonl")
        return [graded, binary, sampling]

    def test_three_stages_layout_and_resume(self, tmp_path: Path) -> None:
        inputs = self._inputs(tmp_path)
        config = FrontTrainingConfig(
            epochs_all=3, epochs_top=30, top=4, epochs_final=150, final=3, baseline=5, lut_bins=2
        )
        calls: list[tuple[str, int, bool]] = []
        out = tmp_path / "out"
        summary = run_front_training(inputs, out, config, train_fn=_stub(calls))
        # Stage 1: 8 + 4 new of the second front + 5 baseline candidates, each trained once.
        assert summary["candidates"] == 17
        assert summary["arms"] == {"graded_synflow": 8, "binary_synflow": 6, BASELINE_ARM: 5}
        stage1 = [c for c in calls if c[1] == 3]
        assert len(stage1) == 17 and len({c[0] for c in stage1}) == 17
        # Stage 2: four per arm; a candidate chosen by several arms is trained once.
        stage2 = [c[0] for c in calls if c[1] == 30]
        assert len(stage2) == len(set(stage2)) == summary["stages"]["2"]["selected"]
        assert summary["stages"]["2"]["selected_per_arm"] == {
            "graded_synflow": 4,
            "binary_synflow": 4,
            BASELINE_ARM: 4,
        }
        # Stage 3 evaluates the test split, the others never do.
        stage3 = [c for c in calls if c[1] == 150]
        assert len(stage3) == 3 and all(c[2] for c in stage3)
        assert not any(c[2] for c in calls if c[1] != 150)
        # Every stage is a ground-truth directory with the extra fields per row.
        for stage, epochs, count in ((1, 3, 17), (2, 30, len(stage2)), (3, 150, 3)):
            directory = out / f"stage{stage}"
            data = load_groundtruth(directory)
            assert len(data.rows) == len(data.usable) == count
            assert data.summary["stage"] == stage and data.summary["epochs"] == epochs
            stage_config = json.loads((directory / "config.json").read_text())
            assert stage_config["config"]["train"]["epochs"] == epochs
            for row in data.rows:
                assert row["stage"] == stage and row["epochs"] == epochs
                assert row["gpu_seconds"] >= 0.0 and row["reused"] is None
                assert row["train"]["epochs_run"] == epochs
                assert row["estimates"]["LUT"] > 0 and row["cost_model"] == "analytical"
                assert row["estimates_by_model"]["emp"]["LUT"] == 2 * row["estimates"]["LUT"]
        shared = next(r for r in _rows(out / "stage1") if r["hash"] == "h003")
        assert shared["arms"] == ["graded_synflow", "binary_synflow"]
        assert (out / "stage3" / "training.jsonl").read_text().count('"test_acc": null') == 0
        index = [json.loads(line) for line in (out / "candidates.jsonl").open()]
        assert len(index) == 17 and index[0]["selected"]["1"] == ["graded_synflow"]
        assert json.loads((out / "config.json").read_text())["front_training"]["top"] == 4
        # Resuming trains nothing and keeps the files.
        before = (out / "stage2" / "training.jsonl").read_text()
        again = run_front_training(inputs, out, config, train_fn=_stub(calls := []))
        assert calls == []
        assert (out / "stage2" / "training.jsonl").read_text() == before
        assert again["stages"] == summary["stages"]

    def test_stage2_selection_is_stratified_per_arm(self, tmp_path: Path) -> None:
        inputs = self._inputs(tmp_path)[:1]
        config = FrontTrainingConfig(epochs_all=1, epochs_top=2, top=4, lut_bins=2, baseline=0)
        calls: list[tuple[str, int, bool]] = []
        run_front_training(inputs, tmp_path / "out", config, train_fn=_stub(calls))
        # Eight front members with 100..12800 LUTs: the stub's accuracy grows with the size,
        # so plain top-4 would be 4..7; the two bins each contribute their two best.
        assert sorted(c[0] for c in calls if c[1] == 2) == ["h002", "h003", "h006", "h007"]
        rows = {r["hash"]: r for r in _rows(tmp_path / "out" / "stage2")}
        assert rows["h007"]["selected_for"] == ["graded_synflow"]

    def test_interrupted_run_resumes_to_the_same_result(self, tmp_path: Path) -> None:
        inputs = self._inputs(tmp_path)
        config = FrontTrainingConfig(epochs_all=3, epochs_top=30, top=3, baseline=4, lut_bins=3)
        reference_calls: list[tuple[str, int, bool]] = []
        run_front_training(inputs, tmp_path / "reference", config, train_fn=_stub(reference_calls))
        calls: list[tuple[str, int, bool]] = []
        stub = _stub(calls)

        def interrupted(*args: Any) -> TrainResult:
            if len(calls) == 20:
                raise KeyboardInterrupt
            return stub(*args)

        with pytest.raises(KeyboardInterrupt):
            run_front_training(inputs, tmp_path / "out", config, train_fn=interrupted)
        assert len(_rows(tmp_path / "out" / "stage1")) == 16 and len(calls) == 20
        run_front_training(inputs, tmp_path / "out", config, train_fn=stub)
        assert calls == reference_calls  # nothing twice, same order, same selection

        def strip(row: dict[str, Any]) -> dict[str, Any]:
            return {k: v for k, v in row.items() if k != "gpu_seconds"}

        for stage in ("stage1", "stage2"):
            assert [strip(r) for r in _rows(tmp_path / "out" / stage)] == [
                strip(r) for r in _rows(tmp_path / "reference" / stage)
            ]

    def test_torn_last_line(self, tmp_path: Path) -> None:
        """A run killed while writing a row: the candidate is trained again on resume."""
        inputs = self._inputs(tmp_path)[:1]
        config = FrontTrainingConfig(epochs_all=1, epochs_top=0, baseline=0)
        out = tmp_path / "out"
        run_front_training(inputs, out, config, train_fn=_stub([]))
        path = out / "stage1" / "training.jsonl"
        lines = path.read_text().splitlines()
        path.write_text("\n".join(lines[:-1]) + "\n" + lines[-1][:40])
        calls: list[tuple[str, int, bool]] = []
        summary = run_front_training(inputs, out, config, train_fn=_stub(calls))
        assert calls == [("h007", 1, False)] and summary["stages"]["1"]["usable"] == 8
        # The reports skip the torn line as well.
        assert len(load_groundtruth(out / "stage1").usable) == 8

    def test_single_failures_and_retry(self, tmp_path: Path) -> None:
        inputs = self._inputs(tmp_path)[:1]
        config = FrontTrainingConfig(epochs_all=1, epochs_top=2, top=8, baseline=0)
        calls: list[tuple[str, int, bool]] = []
        out = tmp_path / "out"
        summary = run_front_training(inputs, out, config, train_fn=_stub(calls, fail="h007"))
        failed = next(r for r in _rows(out / "stage1") if r["hash"] == "h007")
        assert failed["train"]["error"] == "RuntimeError: CUDA out of memory"
        assert summary["stages"]["1"]["done"] == 8 and summary["stages"]["1"]["usable"] == 7
        # The failed candidate is not promoted, the others are.
        assert summary["stages"]["2"]["selected"] == 7
        assert "h007" not in {c[0] for c in calls if c[1] == 2}
        assert load_groundtruth(out / "stage1").summary["usable"] == 7
        # Without --retry-failed the error row counts as done ...
        run_front_training(inputs, out, config, train_fn=_stub(calls := []))
        assert calls == []
        # ... with it the candidate is trained again and then promoted.
        retry = FrontTrainingConfig(
            epochs_all=1, epochs_top=2, top=8, baseline=0, retry_failed=True
        )
        summary = run_front_training(inputs, out, retry, train_fn=_stub(calls))
        assert calls == [("h007", 1, False), ("h007", 2, False)]
        assert summary["stages"]["1"]["usable"] == 8 and summary["stages"]["2"]["usable"] == 8

    def test_dry_run_and_stage_switches(self, tmp_path: Path) -> None:
        inputs = self._inputs(tmp_path)
        calls: list[tuple[str, int, bool]] = []
        config = FrontTrainingConfig(top=4, baseline=5, epochs_final=100)
        out = tmp_path / "out"
        summary = run_front_training(inputs, out, config, train_fn=_stub(calls), dry_run=True)
        assert calls == [] and not (out / "stage1").exists()
        assert summary["dry_run"] and summary["stages"]["1"]["to_train"] == 17
        assert summary["stages"]["2"] == {"epochs": 30, "selected_at_most": 12}
        assert summary["stages"]["3"] == {"epochs": 100, "selected_at_most": 12}
        assert len((out / "candidates.jsonl").read_text().splitlines()) == 17
        # epochs_top = 0 ends after stage 1 (and with it stage 3).
        only_first = FrontTrainingConfig(epochs_top=0, epochs_final=50, baseline=0)
        summary = run_front_training(inputs, tmp_path / "one", only_first, train_fn=_stub(calls))
        assert list(summary["stages"]) == ["1"] and {c[1] for c in calls} == {3}
        assert not (tmp_path / "one" / "stage2").exists()

    def test_config_round_trip(self) -> None:
        config = FrontTrainingConfig(top=7, train=TrainConfig(lr=0.01, batch_size=64), seed=3)
        assert FrontTrainingConfig.from_dict(json.loads(json.dumps(config.to_dict()))) == config
        assert config.recipe(2).epochs == 30 and config.recipe(2).seed == 3
        assert config.recipe(1).lr == 0.01 and config.epochs_of(3) == 0


@pytest.mark.util
class TestReuse:
    """Stage 1 takes over the in-loop training of a ``train:<epochs>`` arm."""

    def _training(self, i: int, epochs: int = 3) -> dict[str, Any]:
        accuracy = 0.5 + 0.01 * i
        return TrainResult(
            val_acc=[accuracy] * epochs,
            final_val_acc=accuracy,
            best_val_acc=accuracy,
            epochs_run=epochs,
            seconds=4.0,
        ).to_dict()

    def _runs(self, root: Path, epochs: int = 3) -> list[Path]:
        trained = []
        for trial in range(5):
            record = _evaluation(trial, 100.0 * 2**trial, 10.0 + trial, trial)
            record.training = self._training(trial, epochs)
            trained.append(record)
        trained[4].training = {**self._training(4, epochs), "error": "boom"}
        train_arm = _write_run(
            root / "search_graded_train3",
            trained,
            config={"quality": f"train:{epochs}"},
            summary=False,
        )
        proxy_arm = _write_run(root / "search_graded_synflow", _front_records(0, 6))
        return [proxy_arm, train_arm]

    def test_reuse_and_fresh_training(self, tmp_path: Path) -> None:
        inputs = self._runs(tmp_path)
        calls: list[tuple[str, int, bool]] = []
        config = FrontTrainingConfig(epochs_all=3, epochs_top=0, baseline=0)
        summary = run_front_training(inputs, tmp_path / "out", config, train_fn=_stub(calls))
        # Candidates 0..3 carry a usable 3-epoch training (found through the second run although
        # the first run lists them first); 4 errored in the loop and 5 was never trained.
        assert sorted(c[0] for c in calls) == ["h004", "h005"]
        assert summary["stages"]["1"]["reused"] == 4 and summary["stages"]["1"]["usable"] == 6
        rows = {r["hash"]: r for r in _rows(tmp_path / "out" / "stage1")}
        assert rows["h002"]["reused"] == "graded_train3" and rows["h002"]["gpu_seconds"] == 0.0
        assert rows["h002"]["train"]["best_val_acc"] == pytest.approx(0.52)
        assert rows["h002"]["epochs"] == 3 and rows["h002"]["arms"] == [
            "graded_synflow",
            "graded_train3",
        ]
        assert rows["h005"]["reused"] is None and rows["h005"]["gpu_seconds"] > 0.0
        stage = json.loads((tmp_path / "out" / "stage1" / "summary.json").read_text())
        assert stage["reused"] == 4 and stage["arms"]["graded_train3"]["trained"] == 5

    def test_no_reuse_when_too_short_different_or_disabled(self, tmp_path: Path) -> None:
        inputs = self._runs(tmp_path)
        for name, config in (
            ("longer", FrontTrainingConfig(epochs_all=5, epochs_top=0, baseline=0)),
            ("disabled", FrontTrainingConfig(epochs_all=3, epochs_top=0, baseline=0, reuse=False)),
            (
                "recipe",
                FrontTrainingConfig(
                    epochs_all=3, epochs_top=0, baseline=0, train=TrainConfig(lr=0.05)
                ),
            ),
        ):
            calls: list[tuple[str, int, bool]] = []
            summary = run_front_training(inputs, tmp_path / name, config, train_fn=_stub(calls))
            assert len(calls) == 6 and summary["stages"]["1"]["reused"] == 0, name
        # A longer in-loop training than stage 1 asks for is taken (it is the better estimate).
        longer = self._runs(tmp_path / "five", epochs=5)
        calls = []
        config = FrontTrainingConfig(epochs_all=3, epochs_top=0, baseline=0)
        run_front_training(longer, tmp_path / "five_out", config, train_fn=_stub(calls))
        assert len(calls) == 2
        assert {r["epochs"] for r in _rows(tmp_path / "five_out" / "stage1") if r["reused"]} == {5}

    def test_recorded_recipe_decides(self, tmp_path: Path) -> None:
        inputs = self._runs(tmp_path)
        config_path = inputs[1] / "config.json"
        run_config = json.loads(config_path.read_text())
        run_config["train"] = {"lr": 0.05, "batch_size": 256}
        config_path.write_text(json.dumps(run_config))
        calls: list[tuple[str, int, bool]] = []
        default = FrontTrainingConfig(epochs_all=3, epochs_top=0, baseline=0)
        run_front_training(inputs, tmp_path / "default", default, train_fn=_stub(calls))
        assert len(calls) == 6  # the search trained with another learning rate
        matching = FrontTrainingConfig(
            epochs_all=3, epochs_top=0, baseline=0, train=TrainConfig(lr=0.05)
        )
        run_front_training(inputs, tmp_path / "matching", matching, train_fn=_stub(calls := []))
        assert len(calls) == 2


def _synthetic_dataset(root: Any = None, device: Any = "cpu") -> ImageDataset:
    """Two separable classes of 8x8 images: dark versus bright."""
    generator = torch.Generator().manual_seed(0)
    labels = torch.arange(96) % 2
    images = torch.where(labels == 0, 40, 200)[:, None, None, None] + torch.randint(
        -20, 21, (96, 3, 8, 8), generator=generator
    )
    images = images.clamp(0, 255).to(torch.uint8)
    dataset = ImageDataset(
        images[:64], labels[:64], images[64:80], labels[64:80], images[80:], labels[80:], 2
    )
    return dataset.to(device)


@pytest.mark.util
def test_real_training_through_a_task(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A tiny run on CPU: real networks of the space, data and recipe from the task registry."""
    monkeypatch.setitem(
        TASKS,
        "synthetic",
        Task(
            name="synthetic",
            input_shape=(3, 8, 8),
            num_classes=2,
            loader=_synthetic_dataset,
            train_defaults={"batch_size": 16, "augment": False},
        ),
    )
    space = SearchSpace(
        SpaceConfig(task="synthetic", input_shape=(3, 8, 8), num_classes=2, max_nodes=6)
    )
    rng = random.Random(0)
    records = []
    while len(records) < 3:
        genotype = space.sample(rng)
        if genotype_hash(genotype) in {r.hash for r in records}:
            continue
        k = len(records)
        record = _evaluation(k, 100.0 * 2**k, 10.0 + k, k, genotype=genotype)
        record.params = count_params(genotype)
        record.nodes = len(infer_shapes(genotype).nodes)
        records.append(record)
    run = _write_run(tmp_path / "search_graded_synflow", records)
    task = get_task("synthetic")
    recipe = TrainConfig(**task.train_defaults)
    config = FrontTrainingConfig(
        epochs_all=1,
        epochs_top=2,
        top=1,
        epochs_final=1,
        final=1,
        baseline=0,
        task=task.name,
        train=recipe,
    )
    dataset = task.load(tmp_path / "data", device="cpu")
    out = tmp_path / "out"
    summary = run_front_training([run], out, config, dataset, "cpu", default_recipe=recipe)
    assert summary["stages"]["1"]["usable"] == 3
    assert summary["stages"]["2"]["usable"] == 1 and summary["stages"]["3"]["usable"] == 1
    first = _rows(out / "stage1")
    assert all(r["train"]["epochs_run"] == 1 and r["train"]["error"] is None for r in first)
    assert all(0.0 <= r["train"]["best_val_acc"] <= 1.0 and r["gpu_seconds"] > 0 for r in first)
    second = _rows(out / "stage2")[0]
    assert second["train"]["epochs_run"] == 2 and len(second["train"]["val_acc"]) == 2
    # The promoted candidate is the most accurate of stage 1 (one LUT bin per candidate here).
    best = max(first, key=lambda r: (r["train"]["best_val_acc"], -r["estimates"]["LUT"]))
    assert second["hash"] == best["hash"]
    final = _rows(out / "stage3")[0]
    assert final["train"]["test_acc"] is not None and final["hash"] == second["hash"]
    stage_config = json.loads((out / "stage2" / "config.json").read_text())
    assert stage_config["config"]["train"]["batch_size"] == 16
    assert stage_config["config"]["train"]["augment"] is False
    # Deterministic for a seed: a second run in a fresh directory gives the same accuracies.
    again = tmp_path / "again"
    run_front_training([run], again, config, dataset, "cpu", default_recipe=recipe)
    assert [r["train"]["val_acc"] for r in _rows(again / "stage1")] == [
        r["train"]["val_acc"] for r in first
    ]


@pytest.mark.util
def test_command_arguments(tmp_path: Path) -> None:
    """Argument handling of ``finn nas train-fronts`` that happens before FINN is prepared."""
    result = CliRunner().invoke(nas_train_fronts, ["--help"])
    assert result.exit_code == 0
    for option in ("--run", "--epochs-all", "--epochs-top", "--top", "--epochs-final", "--final"):
        assert option in result.output
    assert "--baseline" in result.output and "--dry-run" in result.output
    missing = CliRunner().invoke(nas_train_fronts, [str(tmp_path / "out"), "--run", str(tmp_path)])
    assert missing.exit_code == 2 and "--data-root is required" in missing.output
    assert CliRunner().invoke(nas_train_fronts, [str(tmp_path / "out")]).exit_code == 2
