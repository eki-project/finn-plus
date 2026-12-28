"""Tests of the worker pool with parent-enforced deadlines and of the evaluator built on it."""

from __future__ import annotations

import pytest

import multiprocessing
import os
import time
from pathlib import Path
from typing import Any

from finn.nas import evaluate as evaluate_module
from finn.nas.config import FoldingSpec, OracleConfig
from finn.nas.evaluate import EvaluatorConfig, GenotypeEvaluator
from finn.nas.pool import PoolError, WorkerPool
from finn.nas.result import FailureCategory
from finn.nas.space import seed_genotypes
from tests.nas import pool_tasks as tasks


def _alive(pid: int) -> bool:
    """Tell whether a process exists (a reaped or never existing one does not)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        # a zombie still has an entry: it counts as gone
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def _wait_gone(pids: list[int], seconds: float = 10.0) -> list[int]:
    """Return the processes of ``pids`` that still exist after at most ``seconds``."""
    deadline = time.monotonic() + seconds
    left = [pid for pid in pids if _alive(pid)]
    while left and time.monotonic() < deadline:
        time.sleep(0.05)
        left = [pid for pid in left if _alive(pid)]
    return left


@pytest.mark.util
class TestWorkerPool:
    """The pool on its own, with small task functions."""

    def test_results_carry_their_keys(self) -> None:
        with WorkerPool(2) as pool:
            outcomes = dict(pool.run((f"k{i}", tasks.echo, (i * i,)) for i in range(7)))
            assert sorted(outcomes) == sorted(f"k{i}" for i in range(7))
            for i in range(7):
                outcome = outcomes[f"k{i}"]
                assert (outcome.status, outcome.value, outcome.attempts) == ("ok", i * i, 1)
            assert len(pool.pids) == 2
            status = pool.status()
            assert status["running"] == 0 and status["queued"] == 0 and status["workers"] == 2
            pids = list(pool.pids)
        assert _wait_gone(pids) == []

    def test_workers_are_replaced_after_their_tasks(self) -> None:
        with WorkerPool(2, max_tasks_per_worker=2) as pool:
            pids = [o.value for _, o in pool.run((i, tasks.worker_pid, (i,)) for i in range(7))]
            assert len(pids) == 7 and all(pids.count(pid) <= 2 for pid in set(pids))
            assert len(set(pids)) >= 4 and set(pids) <= set(pool.pids)
            started = list(pool.pids)
        assert _wait_gone(started) == []

    def test_hung_task_is_killed_and_the_others_complete(self) -> None:
        t_start = time.monotonic()
        with WorkerPool(2, deadline_s=1.0) as pool:
            batch = [("hung", tasks.hang, ())] + [(i, tasks.echo, (i,)) for i in range(6)]
            outcomes = dict(pool.run(batch))
            assert outcomes["hung"].status == "timeout"
            assert "killed by the parent after" in outcomes["hung"].message
            assert 1.0 <= outcomes["hung"].seconds < 5.0
            assert [outcomes[i].value for i in range(6)] == list(range(6))
            assert all(outcomes[i].status == "ok" for i in range(6))
            assert pool.timeouts == 1 and pool.deaths == 0
            # the pool keeps working, with a replacement for the killed worker
            again = dict(pool.run((i, tasks.echo, (-i,)) for i in range(4)))
            assert [again[i].value for i in range(4)] == [0, -1, -2, -3]
            assert len(pool.pids) == 3
            pids = list(pool.pids)
        assert time.monotonic() - t_start < 30.0
        assert _wait_gone(pids) == []

    def test_kill_takes_the_children_of_the_worker_along(self, tmp_path: Path) -> None:
        pid_file = tmp_path / "child.pid"
        with WorkerPool(1, deadline_s=1.5) as pool:
            ((_, outcome),) = pool.run([("hung", tasks.hang_with_child, (str(pid_file),))])
            assert outcome.status == "timeout"
        assert _wait_gone([int(pid_file.read_text())]) == []

    def test_dying_worker_is_retried_once(self, tmp_path: Path) -> None:
        marker = tmp_path / "marker"
        with WorkerPool(2) as pool:
            batch = [
                ("once", tasks.die_once, (str(marker), "survived")),
                ("always", tasks.die, (3,)),
                *[(i, tasks.echo, (i,)) for i in range(5)],
            ]
            outcomes = dict(pool.run(batch))
            assert (outcomes["once"].status, outcomes["once"].value) == ("ok", "survived")
            assert outcomes["once"].attempts == 2
            assert outcomes["always"].status == "died" and outcomes["always"].attempts == 2
            assert "worker process died (exit code 3)" in outcomes["always"].message
            assert [outcomes[i].value for i in range(5)] == list(range(5))
            assert pool.deaths == 3 and pool.timeouts == 0
            again = dict(pool.run([(0, tasks.echo, ("still usable",))]))
            assert again[0].value == "still usable"
            pids = list(pool.pids)
        assert _wait_gone(pids) == []

    def test_errors_of_a_task_are_outcomes(self) -> None:
        with WorkerPool(1) as pool:
            batch = [
                ("raises", tasks.fail, ("boom",)),
                ("result", tasks.unpicklable, ()),
                ("argument", tasks.echo, (lambda: None,)),
                ("fine", tasks.echo, (1,)),
            ]
            outcomes = dict(pool.run(batch))
        assert (
            outcomes["raises"].status == "error"
            and "ValueError: boom" in outcomes["raises"].message
        )
        assert outcomes["result"].status == "error" and outcomes["argument"].status == "error"
        assert outcomes["fine"].value == 1

    def test_failing_initializer_ends_the_run(self) -> None:
        with WorkerPool(1, initializer=tasks.failing_initializer) as pool:
            with pytest.raises(PoolError, match="no initialization today"):
                list(pool.run([(0, tasks.echo, (0,))]))
            with pytest.raises(PoolError):
                list(pool.run([(0, tasks.echo, (0,))]))
            pids = list(pool.pids)
        assert _wait_gone(pids) == []

    def test_workers_stay_busy_while_the_caller_is_not_waiting(self) -> None:
        with WorkerPool(1) as pool:
            stream = pool.run((i, tasks.sleep_then, (i, 0.2)) for i in range(4))
            assert next(stream)[1].value == 0
            time.sleep(2.0)  # the caller does something else: the worker carries on
            t_start = time.monotonic()
            assert [outcome.value for _, outcome in stream] == [1, 2, 3]
            assert time.monotonic() - t_start < 0.5

    def test_status_and_cancellation(self) -> None:
        with WorkerPool(2) as pool:
            stream = pool.run(
                [("a", tasks.echo, (1,)), ("b", tasks.hang, ()), ("c", tasks.hang, ())]
            )
            assert next(stream)[0] == "a"
            deadline = time.monotonic() + 20.0
            while pool.status()["running"] < 2 and time.monotonic() < deadline:
                time.sleep(0.05)
            time.sleep(0.2)
            status = pool.status()
            assert status["running"] == 2 and status["longest_running_s"] >= 0.2
            assert status["longest_running_key"] in ("b", "c")
            hung = list(pool.pids)
            # abandoning the stream cancels what is left of it
            stream.close()
            assert _wait_gone(hung) == []
            assert dict(pool.run([("d", tasks.echo, (2,))]))["d"].value == 2
            pids = list(pool.pids)
        assert _wait_gone(pids) == []
        assert not [p for p in multiprocessing.active_children() if p.pid in pids]

    def test_closed_pool_rejects_work(self) -> None:
        pool = WorkerPool(1)
        pool.close()
        pool.close()
        with pytest.raises(PoolError, match="closed"):
            list(pool.run([(0, tasks.echo, (0,))]))
        with pytest.raises(ValueError):
            WorkerPool(0)


def _evaluator_config(tmp_path: Path, **kwargs: Any) -> EvaluatorConfig:
    """Evaluator settings; the oracle is never run by these tests."""
    oracle = OracleConfig(
        fpga_part="xc7z020clg400-1",
        folding=FoldingSpec(target_fps=100),
        isolation="inprocess",
        work_dir=str(tmp_path / "oracle"),
    )
    return EvaluatorConfig(oracle=oracle, compute_proxies=False, **kwargs)


@pytest.mark.util
class TestEvaluatorDeadline:
    """``GenotypeEvaluator`` never waits indefinitely for a worker (the task is a stand-in)."""

    @pytest.fixture(autouse=True)
    def _fake_task(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(evaluate_module, "_worker_task", tasks.fake_worker_task)

    def test_hung_and_dying_candidates_are_reported(self, tmp_path: Path) -> None:
        seeds = seed_genotypes()
        genotypes = [seeds["mlp_like"], seeds["cnv_like"]] * 4
        # per candidate: fine, hangs, fine, dies once, dies always, fine, fine, fine
        behaviour = [tasks.OK, tasks.HANG, tasks.OK, tasks.DIE_ONCE, tasks.DIE, 10, 20, 30]
        config = _evaluator_config(tmp_path, timeout_s=2.0, grace_s=0.5)
        assert EvaluatorConfig.from_dict(config.to_dict()).grace_s == 0.5
        assert EvaluatorConfig.from_dict({"oracle": config.oracle.to_dict()}).grace_s == 60.0
        evaluator = GenotypeEvaluator(config, tmp_path / "work", n_workers=2)
        with evaluator:
            pool = evaluator._pool  # noqa: SLF001
            assert pool is not None and pool.deadline_s == 2.5
            evaluations = evaluator.evaluate(genotypes, seeds=behaviour)
            assert [e.genotype for e in evaluations] == genotypes
            for index in (0, 2, 3, 5, 6, 7):
                assert evaluations[index].result.feasible, index
                assert evaluations[index].result.resources_total == {"LUT": float(behaviour[index])}
            hung = evaluations[1]
            assert hung.result.failure_category == FailureCategory.TIMEOUT
            assert hung.result.failure_stage == "worker" and not hung.result.feasible
            assert "killed by the parent after" in hung.result.failure_message
            assert hung.hash == evaluations[3].hash and hung.params > 0 and hung.nodes > 0
            assert 2.5 <= hung.seconds < 10.0
            dead = evaluations[4]
            assert dead.result.failure_category == FailureCategory.INTERNAL_ERROR
            assert dead.result.failure_stage == "worker"
            assert "worker process died" in dead.result.failure_message
            status = evaluator.status()
            assert status["timeouts"] == 1 and status["deaths"] == 3 and status["running"] == 0
            # the pool is usable afterwards, and the stream reports the same by index
            (marker,) = (tmp_path / "work").glob("died_once_*")
            marker.unlink()
            stream = dict(evaluator.evaluate_stream(genotypes[:5], seeds=behaviour[:5]))
            assert sorted(stream) == [0, 1, 2, 3, 4]
            assert [stream[i].result.failure_category for i in range(5)] == [
                FailureCategory.NONE,
                FailureCategory.TIMEOUT,
                FailureCategory.NONE,
                FailureCategory.NONE,
                FailureCategory.INTERNAL_ERROR,
            ]
            assert all(stream[i].genotype == genotypes[i] for i in range(5))
            pids = list(pool.pids)
        assert len(pids) >= 5  # the two workers and replacements for the lost ones
        assert _wait_gone(pids) == []
        assert not [p for p in multiprocessing.active_children() if p.pid in pids]
        assert evaluator.status()["workers"] == 0

    def test_no_deadline_without_a_timeout(self, tmp_path: Path) -> None:
        config = _evaluator_config(tmp_path, timeout_s=0.0)
        with GenotypeEvaluator(config, tmp_path / "work", n_workers=1) as evaluator:
            assert evaluator._pool is not None  # noqa: SLF001
            assert evaluator._pool.deadline_s is None  # noqa: SLF001
        with GenotypeEvaluator(config, tmp_path / "work", n_workers=0) as evaluator:
            assert evaluator._pool is None  # noqa: SLF001
