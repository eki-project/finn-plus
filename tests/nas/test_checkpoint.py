"""Tests of the run checkpoints: the files, and killed runs resumed through them."""

from __future__ import annotations

import pytest

import json
import optuna
import shutil
from click.testing import CliRunner
from pathlib import Path
from typing import TYPE_CHECKING, Any

from finn.interface.run_finn import nas_restore_checkpoint, nas_sample, nas_search
from finn.nas.experiments import sampling
from finn.nas.experiments import search as driver
from finn.nas.experiments.checkpoint import (
    CHECKPOINT_FILE,
    CheckpointMismatchError,
    count_records,
    read_checkpoint,
    restore_checkpoint,
    save_checkpoint,
)
from finn.nas.experiments.sampling import run_sampling
from finn.nas.experiments.search import run_search
from finn.nas.search import SearchConfig
from tests.nas.test_search import SMALL_SPACE, _evaluator_config, _StubEvaluator

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence

    from finn.nas.evaluate import CandidateEvaluation
    from finn.nas.space.genotype import Genotype


class _KilledError(Exception):
    """Stands for the death of the job in the middle of a batch."""


class _InterruptingEvaluator(_StubEvaluator):
    """The stub oracle of the search tests, able to die and to look around between batches."""

    #: Number of the ``evaluate_stream`` call (1-based) that dies after ``kill_after`` results.
    kill_at: int | None = None
    kill_after: int = 0
    #: Called at the start of every ``evaluate_stream`` call.
    hook: Callable[[], None] | None = None
    evaluated: list[str] = []

    def evaluate_stream(
        self,
        genotypes: Iterable[Genotype],
        seeds: Sequence[int] | None = None,
        max_in_flight: int | None = None,
    ) -> Iterator[tuple[int, CandidateEvaluation]]:
        """Yield the stub results, dying where configured."""
        cls = type(self)
        if cls.hook is not None:
            cls.hook()
        dying = cls.kill_at is not None and len(self.calls) + 1 == cls.kill_at
        if dying and cls.kill_after == 0:
            self.calls.append(0)
            raise _KilledError
        for count, (index, evaluation) in enumerate(
            super().evaluate_stream(genotypes, seeds, max_in_flight)
        ):
            if dying and count == cls.kill_after:
                raise _KilledError
            cls.evaluated.append(evaluation.hash)
            yield index, evaluation


@pytest.fixture
def evaluator(monkeypatch: pytest.MonkeyPatch) -> type[_InterruptingEvaluator]:
    """Install the interrupting stub in both drivers, reset."""
    _StubEvaluator.calls = []
    monkeypatch.setattr(_StubEvaluator, "order", "forward")
    monkeypatch.setattr(_InterruptingEvaluator, "kill_at", None)
    monkeypatch.setattr(_InterruptingEvaluator, "kill_after", 0)
    monkeypatch.setattr(_InterruptingEvaluator, "hook", None)
    monkeypatch.setattr(_InterruptingEvaluator, "evaluated", [])
    monkeypatch.setattr(driver, "GenotypeEvaluator", _InterruptingEvaluator)
    monkeypatch.setattr(sampling, "GenotypeEvaluator", _InterruptingEvaluator)
    return _InterruptingEvaluator


@pytest.mark.util
class TestCheckpointFiles:
    """The checkpoint directory on its own."""

    def _run_dir(self, path: Path, records: int, extra: str = "") -> list[Path]:
        path.mkdir(parents=True, exist_ok=True)
        (path / "records.jsonl").write_text("".join(f'{{"n": {i}}}\n' for i in range(records)))
        (path / "study.journal").write_text(f"journal of {records}{extra}\n")
        return [path / "records.jsonl", path / "study.journal", path / "missing.json"]

    def test_save_read_restore(self, tmp_path: Path) -> None:
        checkpoint = tmp_path / "store" / "partial"
        assert read_checkpoint(checkpoint) is None
        assert restore_checkpoint(checkpoint, tmp_path / "new") is None
        state = {"kind": "search", "records_file": "records.jsonl", "records": 3, "generation": 0}
        pointer = save_checkpoint(checkpoint, self._run_dir(tmp_path / "run", 3), state)
        assert pointer["current"] == "state-000001" and pointer["records"] == 3
        assert set(pointer["files"]) == {"records.jsonl", "study.journal"}  # existing files only
        on_disk = json.loads((checkpoint / CHECKPOINT_FILE).read_text())
        assert on_disk == pointer and on_disk["timestamp"].endswith("+00:00")
        again = read_checkpoint(checkpoint)
        assert again is not None and again["path"] == checkpoint / "state-000001"
        # a later state replaces the earlier one, which is removed
        state["records"], state["generation"] = 5, 1
        save_checkpoint(checkpoint, self._run_dir(tmp_path / "run", 5), state)
        assert sorted(p.name for p in checkpoint.iterdir()) == [CHECKPOINT_FILE, "state-000002"]
        # restored into an empty directory, and into one that is behind
        for records in (0, 4):
            target = tmp_path / f"target{records}"
            self._run_dir(target, records, " (stale)")
            restored = restore_checkpoint(checkpoint, target)
            assert restored is not None and restored["generation"] == 1
            assert count_records(target / "records.jsonl") == 5
            assert (target / "study.journal").read_text() == "journal of 5\n"
            assert sorted(p.name for p in target.iterdir()) == ["records.jsonl", "study.journal"]
        # a directory that is level or ahead is left alone, level only on request
        for records in (5, 6):
            target = tmp_path / f"target{records}"
            self._run_dir(target, records, " (local)")
            assert restore_checkpoint(checkpoint, target) is None
            assert (target / "study.journal").read_text() == f"journal of {records} (local)\n"
        assert restore_checkpoint(checkpoint, tmp_path / "target6", when_level=True) is None
        assert restore_checkpoint(checkpoint, tmp_path / "target5", when_level=True) is not None
        assert (tmp_path / "target5" / "study.journal").read_text() == "journal of 5\n"

    def test_a_crash_leaves_a_consistent_checkpoint(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import finn.nas.experiments.checkpoint as module

        checkpoint = tmp_path / "partial"
        state = {"kind": "search", "records_file": "records.jsonl", "records": 3}
        save_checkpoint(checkpoint, self._run_dir(tmp_path / "run", 3), state)

        def consistent() -> None:
            pointer = read_checkpoint(checkpoint)
            assert pointer is not None and pointer["records"] == 3
            assert count_records(pointer["path"] / "records.jsonl") == 3
            assert (pointer["path"] / "study.journal").read_text() == "journal of 3\n"

        files = self._run_dir(tmp_path / "run", 7)
        state["records"] = 7
        # the save dies while it copies, after the copy, and before the pointer is switched
        real_copy, real_rename, real_replace = (
            module._copy_synced,
            module.os.rename,
            module.os.replace,
        )
        copies: list[Path] = []

        def dying_copy(source: Path, target: Path) -> int:
            if copies:
                target.write_bytes(source.read_bytes()[:5])
                raise _KilledError
            copies.append(source)
            return real_copy(source, target)

        def dying(*args: Any) -> None:
            raise _KilledError

        for attribute, target, replacement in (
            ("_copy_synced", module, dying_copy),
            ("rename", module.os, dying),
            ("replace", module.os, dying),
        ):
            with monkeypatch.context() as patch:
                patch.setattr(target, attribute, replacement)
                with pytest.raises(_KilledError):
                    save_checkpoint(checkpoint, files, state)
            consistent()
        assert (module._copy_synced, module.os.rename, module.os.replace) == (
            real_copy,
            real_rename,
            real_replace,
        )
        # the next save succeeds and clears what the crashed ones left behind
        pointer = save_checkpoint(checkpoint, files, state)
        assert sorted(p.name for p in checkpoint.iterdir()) == [CHECKPOINT_FILE, pointer["current"]]
        assert count_records(read_checkpoint(checkpoint)["path"] / "records.jsonl") == 7  # type: ignore[index]

    def test_unusable_pointers(self, tmp_path: Path) -> None:
        checkpoint = tmp_path / "partial"
        state = {"records_file": "records.jsonl", "records": 3, "run": {"seed": 1, "space": "a"}}
        pointer = save_checkpoint(checkpoint, self._run_dir(tmp_path / "run", 3), state)
        # the state of another run is refused, not mixed in
        with pytest.raises(CheckpointMismatchError, match="differs in seed"):
            restore_checkpoint(checkpoint, tmp_path / "t", run={"seed": 2, "space": "a"})
        assert not (tmp_path / "t").exists()
        assert restore_checkpoint(checkpoint, tmp_path / "t", run={"seed": 1, "space": "a"})
        # a truncated file (a copy taken while the checkpoint was written) is not used
        (checkpoint / pointer["current"] / "records.jsonl").write_text('{"n": 0}\n')
        assert read_checkpoint(checkpoint) is None
        assert restore_checkpoint(checkpoint, tmp_path / "t2") is None
        (checkpoint / CHECKPOINT_FILE).write_text("{ not json")
        assert read_checkpoint(checkpoint) is None

    def test_restore_command(self, tmp_path: Path) -> None:
        checkpoint = tmp_path / "partial"

        def restore() -> str:
            result = CliRunner().invoke(
                nas_restore_checkpoint, [str(checkpoint), str(tmp_path / "o")]
            )
            assert result.exit_code == 0
            return " ".join(result.output.split())  # the console wraps long lines

        assert "No usable checkpoint" in restore()
        state = {"kind": "search", "records_file": "records.jsonl", "records": 3}
        save_checkpoint(checkpoint, self._run_dir(tmp_path / "run", 3), state)
        assert "Restored" in restore()
        assert count_records(tmp_path / "o" / "records.jsonl") == 3
        assert "nothing restored" in restore()

    def test_commands_list_the_options(self) -> None:
        result = CliRunner().invoke(nas_search, ["--help"])
        for option in ("--checkpoint-dir", "--train-max-seconds", "--eval-grace"):
            assert option in result.output, option
        result = CliRunner().invoke(nas_sample, ["--help"])
        for option in ("--checkpoint-dir", "--checkpoint-every", "--eval-grace"):
            assert option in result.output, option


def _essentials(run: Path) -> list[tuple[Any, ...]]:
    """What has to agree between two runs of a search: per trial, genotype and values."""
    records = driver.read_records(run / driver.RECORDS_FILE)
    return [
        (
            r.meta["trial"],
            r.genotype,
            r.meta["values"],
            r.meta["generation"],
            r.meta["violation"],
            r.meta.get("duplicate_of"),
        )
        for r in records
    ]


def _journal_trials(journal: Path, tmp_path: Path) -> list[optuna.trial.FrozenTrial]:
    """The trials of a copy of ``journal`` (reading must not touch the original)."""
    copy = tmp_path / f"journal_copy_{len(list(tmp_path.glob('journal_copy_*')))}"
    shutil.copyfile(journal, copy)
    study = optuna.load_study(
        study_name=driver.STUDY_NAME,
        storage=optuna.storages.JournalStorage(
            optuna.storages.journal.JournalFileBackend(str(copy))
        ),
    )
    return study.get_trials(deepcopy=False)


@pytest.mark.util
class TestSearchCheckpoint:
    """A search that is killed and resumed through its checkpoint."""

    def _run(self, tmp_path: Path, name: str, **kwargs: Any) -> dict[str, Any]:
        config = SearchConfig(
            population_size=6,
            budget=kwargs.pop("budget", 30),
            objectives=["proxy", "LUT", "cycles"],
            seed=kwargs.pop("seed", 1),
            algorithm=kwargs.pop("algorithm", "nsga2"),
            feasibility=kwargs.pop("feasibility", "constraint"),
        )
        return run_search(
            SMALL_SPACE,
            _evaluator_config(tmp_path, compute_proxies=True),
            config,
            tmp_path / name,
            n_workers=2,
            **kwargs,
        )

    @pytest.mark.parametrize(
        ("algorithm", "feasibility"),
        [("nsga2", "constraint"), ("nsga2", "discard"), ("random", "constraint")],
    )
    def test_killed_and_resumed_equals_uninterrupted(
        self,
        tmp_path: Path,
        evaluator: type[_InterruptingEvaluator],
        algorithm: str,
        feasibility: str,
    ) -> None:
        settings = {"algorithm": algorithm, "feasibility": feasibility}
        self._run(tmp_path, "reference", **settings)
        reference = _essentials(tmp_path / "reference")
        assert [entry[0] for entry in reference] == list(range(30))
        assert len({json.dumps(entry[1], sort_keys=True) for entry in reference}) > 6
        checkpoint = tmp_path / "store" / "partial" / "search"
        messages: list[str] = []
        # the job dies in its third batch (asked, not evaluated); the next one starts with an
        # empty directory
        _StubEvaluator.calls = []
        evaluator.kill_at = 3
        with pytest.raises(_KilledError):
            self._run(tmp_path, "killed", checkpoint_dir=checkpoint, **settings)
        pointer = read_checkpoint(checkpoint)
        assert pointer is not None and pointer["kind"] == "search"
        saved = pointer["records"]
        assert 0 < saved < 30 and pointer["trials"] == saved and pointer["budget"] == 30
        assert count_records(tmp_path / "killed" / driver.RECORDS_FILE) == saved
        evaluator.kill_at = None
        summary = self._run(
            tmp_path, "resumed", checkpoint_dir=checkpoint, progress=messages.append, **settings
        )
        assert any(f"restored {saved} trials from the checkpoint" in m for m in messages)
        assert summary["count"] == 30
        assert _essentials(tmp_path / "resumed") == reference
        # resumed in the directory of the killed job (its journal holds the trials of the
        # interrupted batch): the checkpoint, which is level with its records, wins
        shutil.rmtree(checkpoint)
        _StubEvaluator.calls = []
        evaluator.kill_at = 3
        with pytest.raises(_KilledError):
            self._run(tmp_path, "same", checkpoint_dir=checkpoint, **settings)
        evaluator.kill_at = None
        self._run(tmp_path, "same", checkpoint_dir=checkpoint, **settings)
        assert _essentials(tmp_path / "same") == reference
        # the finished run is in the checkpoint, summary included
        final = read_checkpoint(checkpoint)
        assert final is not None and final["records"] == 30
        assert set(final["files"]) == {
            driver.RECORDS_FILE,
            driver.JOURNAL_FILE,
            driver.CONFIG_FILE,
            driver.SUMMARY_FILE,
        }
        assert json.loads((final["path"] / driver.SUMMARY_FILE).read_text())["count"] == 30

    def test_checkpoint_taken_mid_run_is_self_consistent(
        self, tmp_path: Path, evaluator: type[_InterruptingEvaluator]
    ) -> None:
        checkpoint = tmp_path / "partial"
        seen: list[int] = []

        def inspect() -> None:
            pointer = read_checkpoint(checkpoint)
            if pointer is None:
                assert not seen
                return
            state = pointer["path"]
            records = driver.read_records(state / driver.RECORDS_FILE)
            assert len(records) == pointer["records"] == 6 * (len(seen) + 1)
            assert pointer["generation"] == len(seen) == records[-1].meta["generation"]
            trials = _journal_trials(state / driver.JOURNAL_FILE, tmp_path)
            # the journal holds exactly the trials of the records: none running, none missing
            assert [t.number for t in trials] == [r.meta["trial"] for r in records]
            assert all(t.state == optuna.trial.TrialState.COMPLETE for t in trials)
            assert [t.user_attrs["hash"] for t in trials] == [r.hash for r in records]
            assert json.loads((state / driver.CONFIG_FILE).read_text())["search"]["seed"] == 1
            for name, size in pointer["files"].items():
                assert (state / name).stat().st_size == size
            seen.append(pointer["records"])

        evaluator.hook = inspect
        self._run(tmp_path, "run", checkpoint_dir=checkpoint)
        assert seen == [6, 12, 18, 24]
        # with and without a checkpoint directory the run is the same
        evaluator.hook = None
        self._run(tmp_path, "plain")
        assert _essentials(tmp_path / "run") == _essentials(tmp_path / "plain")

    def test_extended_run_continues_the_sequence(
        self, tmp_path: Path, evaluator: type[_InterruptingEvaluator]
    ) -> None:
        """A second session proposes what the first would have (also without a checkpoint)."""
        self._run(tmp_path, "reference")
        self._run(tmp_path, "extended", budget=12)
        self._run(tmp_path, "extended", budget=30)
        assert _essentials(tmp_path / "extended") == _essentials(tmp_path / "reference")

    def test_failing_checkpoint_does_not_end_the_run(
        self,
        tmp_path: Path,
        evaluator: type[_InterruptingEvaluator],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        saves: list[int] = []

        def flaky(directory: Path, files: Any, state: dict[str, Any]) -> dict[str, Any]:
            saves.append(state["records"])
            if state["records"] in (12, 18):
                raise OSError(28, "No space left on device")
            return save_checkpoint(directory, files, state)

        monkeypatch.setattr(driver, "save_checkpoint", flaky)
        monkeypatch.setattr(sampling, "save_checkpoint", flaky)
        checkpoint = tmp_path / "partial"
        messages: list[str] = []
        summary = self._run(
            tmp_path, "run", budget=24, checkpoint_dir=checkpoint, progress=messages.append
        )
        assert summary["count"] == 24 and saves == [6, 12, 18, 24, 24]
        warnings = [m for m in messages if m.startswith("WARNING: no checkpoint")]
        assert len(warnings) == 2 and "after 12 trials" in warnings[0]
        assert "No space left on device" in warnings[0]
        final = read_checkpoint(checkpoint)
        assert final is not None and final["records"] == 24
        # sampling likewise
        saves.clear()
        messages.clear()
        run_sampling(
            SMALL_SPACE,
            _evaluator_config(tmp_path, compute_proxies=True),
            24,
            3,
            tmp_path / "sampling",
            n_workers=2,
            checkpoint_dir=tmp_path / "partial_sampling",
            checkpoint_every=6,
            progress=messages.append,
        )
        assert 12 in saves and any("WARNING: no checkpoint after 12 records" in m for m in messages)
        assert read_checkpoint(tmp_path / "partial_sampling") is not None

    def test_checkpoint_of_another_run_is_refused(
        self, tmp_path: Path, evaluator: type[_InterruptingEvaluator]
    ) -> None:
        checkpoint = tmp_path / "partial"
        self._run(tmp_path, "first", budget=12, checkpoint_dir=checkpoint)
        with pytest.raises(CheckpointMismatchError, match="differs in search"):
            self._run(tmp_path, "second", budget=12, seed=2, checkpoint_dir=checkpoint)
        # a larger budget is the same run
        self._run(tmp_path, "third", budget=18, checkpoint_dir=checkpoint)
        assert count_records(tmp_path / "third" / driver.RECORDS_FILE) == 18


@pytest.mark.util
class TestSamplingCheckpoint:
    """Random sampling that is killed and resumed through its checkpoint."""

    def _run(self, tmp_path: Path, name: str, count: int = 40, **kwargs: Any) -> dict[str, Any]:
        return run_sampling(
            SMALL_SPACE,
            _evaluator_config(tmp_path, compute_proxies=True),
            count,
            kwargs.pop("seed", 3),
            tmp_path / name,
            n_workers=2,
            **kwargs,
        )

    def test_killed_and_resumed_without_reevaluating(
        self, tmp_path: Path, evaluator: type[_InterruptingEvaluator]
    ) -> None:
        self._run(tmp_path, "reference")
        reference = sampling.read_records(tmp_path / "reference" / sampling.RECORDS_FILE)
        assert len(evaluator.evaluated) == len(reference) > 20
        checkpoint = tmp_path / "partial"
        evaluator.evaluated = []
        _StubEvaluator.calls = []
        evaluator.kill_at, evaluator.kill_after = 1, 17
        with pytest.raises(_KilledError):
            self._run(tmp_path, "killed", checkpoint_dir=checkpoint, checkpoint_every=5)
        pointer = read_checkpoint(checkpoint)
        # the records of the last full interval: 15 of the 17 that were written
        assert pointer is not None and pointer["kind"] == "sampling" and pointer["records"] == 15
        assert count_records(pointer["path"] / sampling.RECORDS_FILE) == 15
        assert count_records(tmp_path / "killed" / sampling.RECORDS_FILE) == 17
        first = list(evaluator.evaluated)
        evaluator.kill_at = None
        messages: list[str] = []
        summary = self._run(
            tmp_path,
            "resumed",
            checkpoint_dir=checkpoint,
            checkpoint_every=5,
            progress=messages.append,
        )
        assert any("restored 15 records from the checkpoint" in m for m in messages)
        records = sampling.read_records(tmp_path / "resumed" / sampling.RECORDS_FILE)
        assert summary["count"] == len(records) == len(reference)
        assert sorted(r.hash for r in records) == sorted(r.hash for r in reference)
        by_hash = {r.hash: r for r in reference}
        for record in records:
            assert record.meta == by_hash[record.hash].meta
            assert record.result.to_dict() == by_hash[record.hash].result.to_dict()
        # nothing that the checkpoint held was evaluated again
        second = evaluator.evaluated[len(first) :]
        assert len(second) == len(reference) - 15
        assert not set(second) & set(first[:15])
        final = read_checkpoint(checkpoint)
        assert final is not None and final["records"] == len(reference)
        assert sampling.SUMMARY_FILE in final["files"]
        # a finished run is not restored over, and another seed is another run
        assert restore_checkpoint(checkpoint, tmp_path / "resumed") is None
        with pytest.raises(CheckpointMismatchError, match="differs in seed"):
            self._run(tmp_path, "other", seed=4, checkpoint_dir=checkpoint)
