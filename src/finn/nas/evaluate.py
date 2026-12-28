"""Evaluate genotypes of the search space with the oracle (and proxies) in worker processes.

One evaluation builds the Brevitas module, gives its batch norms trained-looking parameters,
calibrates the activation quantizer scales with a few forward passes (see
:mod:`finn.nas.calibrate`), exports it, runs the oracle pipeline in the worker itself and
optionally scores the network with the zero-cost proxies. Workers are spawned once and reused,
which amortizes the several seconds it takes to import the compiler.

Every evaluation has two time limits: an alarm inside the worker (precise and cheap, but a
Python signal handler only runs between bytecodes) and a deadline that the parent enforces by
killing the worker (:mod:`finn.nas.pool`), for the candidates that hang inside native code.
"""

from __future__ import annotations

import os
import signal
import tempfile
import time
import torch
from dataclasses import asdict, dataclass, field
from pathlib import Path
from torch import nn
from typing import TYPE_CHECKING, Any, Self

from finn.nas.config import OracleConfig
from finn.nas.pool import TaskOutcome, WorkerPool
from finn.nas.result import EvalResult, FailureCategory
from finn.nas.threads import single_threaded_environment

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    from finn.nas.space.genotype import Genotype


def randomize_batchnorm(model: nn.Module, seed: int = 0) -> nn.Module:
    """Give every batch norm in ``model`` per-channel parameters as a trained network has.

    A freshly constructed batch norm is an identity, which FINN's streamlining moves and
    absorbs like a scalar; the per-channel scale and shift of a trained one cannot always be
    absorbed. Evaluating untrained candidates would therefore accept topologies that fail
    after training. Done in place; deterministic for ``seed``.
    """
    generator = torch.Generator().manual_seed(seed)
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
            n = module.num_features
            with torch.no_grad():
                module.running_mean.copy_(torch.randn(n, generator=generator) * 0.5)
                module.running_var.copy_(torch.rand(n, generator=generator) + 0.5)
                module.weight.copy_(torch.rand(n, generator=generator) + 0.5)
                module.bias.copy_(torch.randn(n, generator=generator) * 0.5)
    return model


@dataclass
class CandidateEvaluation:
    """Everything recorded about one evaluated genotype."""

    genotype: dict[str, Any]
    hash: str
    result: EvalResult
    #: Zero-cost proxy scores (``finn.nas.zc.ProxyResult.to_dict()``), if computed.
    proxies: dict[str, Any] | None = None
    #: Outcome of a training of the candidate (``finn.nas.train.TrainResult.to_dict()``), if
    #: one was run, e.g. the short in-loop training behind a ``train:<epochs>`` quality signal.
    training: dict[str, Any] | None = None
    params: int = 0
    nodes: int = 0
    seconds: float = 0.0
    #: Free-form bookkeeping of the caller (sample index, generation, ...).
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        d = asdict(self)
        d["result"] = self.result.to_dict()
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CandidateEvaluation:
        """Reconstruct from :meth:`to_dict` output."""
        data = dict(data)
        data["result"] = EvalResult.from_dict(data["result"])
        return cls(**data)


@dataclass
class EvaluatorConfig:
    """Settings of :class:`GenotypeEvaluator` that are shipped to the workers."""

    oracle: OracleConfig
    #: Zero-cost proxy measures to compute (``None``: the defaults, ``[]``: none).
    proxy_measures: list[str] | None = None
    compute_proxies: bool = True
    randomize_batchnorm: bool = True
    #: Forward passes in train mode that initialize the activation scales before export
    #: (0 disables calibration: every activation then exports the degenerate initial scale).
    calibration_steps: int = 20
    calibration_batch_size: int = 128
    #: Time limit per candidate, enforced inside the worker (0 or less: none).
    timeout_s: float = 300.0
    #: A worker whose candidate is still running this long after ``timeout_s`` is killed by
    #: the parent: the limit inside the worker cannot interrupt native code.
    grace_s: float = 60.0

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "oracle": self.oracle.to_dict(),
            "proxy_measures": self.proxy_measures,
            "compute_proxies": self.compute_proxies,
            "randomize_batchnorm": self.randomize_batchnorm,
            "calibration_steps": self.calibration_steps,
            "calibration_batch_size": self.calibration_batch_size,
            "timeout_s": self.timeout_s,
            "grace_s": self.grace_s,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvaluatorConfig:
        """Reconstruct from :meth:`to_dict` output."""
        data = dict(data)
        data["oracle"] = OracleConfig.from_dict(data["oracle"])
        return cls(**data)


class _TimeoutError(Exception):
    """Raised by the alarm handler when a candidate exceeds its time limit."""


def _alarm(signum: int, frame: Any) -> None:  # noqa: ARG001
    """Signal handler turning ``SIGALRM`` into :class:`_TimeoutError`."""
    raise _TimeoutError


def candidate_dir(work_dir: Path, ghash: str) -> Path:
    """Create a fresh directory for one evaluation of the genotype with hash ``ghash``.

    Named after the hash so that kept artifacts are easy to find, and unique so that concurrent
    evaluations of the same genotype (duplicate draws, re-evaluations) never share files.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"{ghash[:16]}-", dir=work_dir))


def evaluate_genotype(
    genotype: Genotype,
    config: EvaluatorConfig,
    work_dir: Path,
    seed: int = 0,
    proxy_batch: tuple[torch.Tensor, torch.Tensor] | None = None,
    calibration_inputs: torch.Tensor | None = None,
) -> CandidateEvaluation:
    """Evaluate one genotype in the current process (what a worker runs per task).

    ``calibration_inputs`` are normalized network inputs for the calibration passes; without
    them (and without a proxy batch to fall back on) uniform random inputs are used.
    """
    from finn.nas.calibrate import calibrate, synthetic_inputs
    from finn.nas.export import export_candidate
    from finn.nas.hashing import hash_candidate
    from finn.nas.pipeline import run_pipeline
    from finn.nas.space import count_params, genotype_hash, infer_shapes
    from finn.nas.space.build import to_module

    t_start = time.perf_counter()
    ghash = genotype_hash(genotype)
    info = infer_shapes(genotype)
    evaluation = CandidateEvaluation(
        genotype=genotype,
        hash=ghash,
        result=EvalResult(),
        params=count_params(genotype),
        nodes=len(info.nodes),
    )
    cand_dir = candidate_dir(work_dir, ghash)
    torch.manual_seed(seed)
    use_alarm = hasattr(signal, "SIGALRM") and config.timeout_s > 0
    if use_alarm:
        signal.signal(signal.SIGALRM, _alarm)
        signal.setitimer(signal.ITIMER_REAL, config.timeout_s)
    try:
        model = to_module(genotype)
        if config.randomize_batchnorm:
            randomize_batchnorm(model, seed)
        inputs = calibration_inputs
        if inputs is None and proxy_batch is not None:
            inputs = proxy_batch[0]
        if inputs is None:
            inputs = synthetic_inputs(
                tuple(genotype["input_shape"]), config.calibration_batch_size, seed
            )
        calibrate(model, inputs, config.calibration_steps, config.calibration_batch_size)
        input_shape = (1, *genotype["input_shape"])
        try:
            onnx_path = export_candidate(model, input_shape, cand_dir / "model.onnx")
        except (KeyboardInterrupt, SystemExit, _TimeoutError):
            raise
        except Exception as exc:
            evaluation.result = EvalResult.failed(
                "export", FailureCategory.EXPORT_FAILED, f"{type(exc).__name__}: {exc}"[:500]
            )
        else:
            evaluation.result = run_pipeline(onnx_path, config.oracle, cand_dir)
            evaluation.result.candidate_hash = hash_candidate(onnx_path, config.oracle)
        if config.compute_proxies and proxy_batch is not None:
            from finn.nas.zc import compute_proxies

            inputs, targets = proxy_batch
            proxies = compute_proxies(
                model,
                inputs,
                targets,
                config.proxy_measures,
                num_classes=genotype["num_classes"],
                device="cpu",
                seed=seed,
            )
            evaluation.proxies = proxies.to_dict()
    except _TimeoutError:
        evaluation.result = EvalResult.failed(
            "worker",
            FailureCategory.TIMEOUT,
            f"Evaluation exceeded {config.timeout_s:.0f} s.",
        )
    except Exception as exc:  # one broken candidate must not end a run of thousands
        evaluation.result = EvalResult.failed(
            "worker", FailureCategory.INTERNAL_ERROR, f"{type(exc).__name__}: {exc}"[:500]
        )
    finally:
        if use_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0)
        if config.oracle.keep_artifacts == "never":
            import shutil

            shutil.rmtree(cand_dir, ignore_errors=True)
    evaluation.seconds = time.perf_counter() - t_start
    return evaluation


_WORKER_STATE: dict[str, Any] = {}


def _worker_init(
    build_dir: str,
    proxy_batch: tuple[torch.Tensor, torch.Tensor] | None,
    calibration_inputs: torch.Tensor | None,
) -> None:
    """Prepare a worker process: own FINN build directory, one thread, data batches in memory."""
    from finn.nas.threads import limit_to_single_thread

    os.environ["FINN_BUILD_DIR"] = build_dir
    limit_to_single_thread()
    _WORKER_STATE["proxy_batch"] = proxy_batch
    _WORKER_STATE["calibration_inputs"] = calibration_inputs


def _worker_task(
    genotype: Genotype, config_dict: dict[str, Any], work_dir: str, seed: int
) -> dict[str, Any]:
    """Task function run in a worker; returns a JSON-serializable evaluation."""
    config = EvaluatorConfig.from_dict(config_dict)
    evaluation = evaluate_genotype(
        genotype,
        config,
        Path(work_dir),
        seed,
        _WORKER_STATE.get("proxy_batch"),
        _WORKER_STATE.get("calibration_inputs"),
    )
    return evaluation.to_dict()


def failed_evaluation(
    genotype: Genotype, category: FailureCategory, message: str, seconds: float = 0.0
) -> CandidateEvaluation:
    """Return the record of a genotype whose evaluation did not come back from its worker."""
    from finn.nas.space import count_params, genotype_hash, infer_shapes

    evaluation = CandidateEvaluation(
        genotype=genotype,
        hash=genotype_hash(genotype),
        result=EvalResult.failed("worker", category, message[:500]),
        seconds=seconds,
    )
    try:
        evaluation.params = count_params(genotype)
        evaluation.nodes = len(infer_shapes(genotype).nodes)
    except Exception:  # the sizes are a courtesy, the verdict is what counts
        pass
    return evaluation


class GenotypeEvaluator:
    """Evaluate many genotypes with a pool of worker processes.

    Use as a context manager; ``n_workers=0`` evaluates in the calling process (useful for
    tests and debugging, no timeout then unless running on a platform with ``SIGALRM``).

    With workers no evaluation is waited for indefinitely: a candidate that is still running
    ``config.grace_s`` seconds after its ``config.timeout_s`` has its worker killed and is
    recorded as a ``TIMEOUT`` (stage ``worker``), and a candidate whose worker process dies
    (out of memory, segmentation fault) is evaluated once more and recorded as an
    ``INTERNAL_ERROR`` if that worker dies as well. The other candidates are not affected.
    """

    def __init__(
        self,
        config: EvaluatorConfig,
        work_dir: str | Path,
        n_workers: int = 1,
        proxy_batch: tuple[torch.Tensor, torch.Tensor] | None = None,
        max_tasks_per_worker: int = 50,
        calibration_inputs: torch.Tensor | None = None,
    ) -> None:
        """Create the evaluator; the pool starts on first use.

        ``calibration_inputs`` default to the inputs of ``proxy_batch``; without either, the
        candidates are calibrated on uniform random inputs.
        """
        self.config = config
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.n_workers = n_workers
        self.proxy_batch = None
        if proxy_batch is not None:
            self.proxy_batch = (proxy_batch[0].detach().cpu(), proxy_batch[1].detach().cpu())
        self.calibration_inputs = None
        if calibration_inputs is not None:
            self.calibration_inputs = calibration_inputs.detach().cpu()
        self.max_tasks_per_worker = max_tasks_per_worker
        self._pool: WorkerPool | None = None

    def __enter__(self) -> Self:
        """Create the worker pool (its processes are single-threaded, see ``finn.nas.threads``)."""
        if self.n_workers > 0:
            single_threaded_environment()
            timeout = self.config.timeout_s
            self._pool = WorkerPool(
                self.n_workers,
                initializer=_worker_init,
                initargs=(
                    str(self.work_dir / "finn_tmp"),
                    self.proxy_batch,
                    self.calibration_inputs,
                ),
                max_tasks_per_worker=self.max_tasks_per_worker,
                deadline_s=timeout + max(0.0, self.config.grace_s) if timeout > 0 else None,
            )
        return self

    def __exit__(self, *exc: object) -> None:
        """Shut the worker pool down."""
        self.close()

    def close(self) -> None:
        """Shut the worker pool down (idempotent); evaluations still running are killed."""
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    def status(self) -> dict[str, Any]:
        """Return what the workers are doing right now (see ``WorkerPool.status``).

        ``running`` and ``queued`` count candidates, ``longest_running_s`` is the time the
        longest-running one has been in its worker, ``timeouts`` and ``deaths`` count the
        workers killed at the deadline resp. lost so far. All zero without a pool.
        """
        if self._pool is None:
            return {
                "workers": 0,
                "running": 0,
                "queued": 0,
                "longest_running_s": 0.0,
                "longest_running_key": None,
                "timeouts": 0,
                "deaths": 0,
            }
        return self._pool.status()

    def _evaluation(self, genotype: Genotype, outcome: TaskOutcome) -> CandidateEvaluation:
        """Turn the outcome of a worker task into the evaluation of ``genotype``."""
        if outcome.status == "ok":
            return CandidateEvaluation.from_dict(outcome.value)
        if outcome.status == "timeout":
            message = (
                f"Worker {outcome.message}: the evaluation did not stop at its time limit of "
                f"{self.config.timeout_s:.0f} s (+ {self.config.grace_s:.0f} s grace)."
            )
            return failed_evaluation(genotype, FailureCategory.TIMEOUT, message, outcome.seconds)
        if outcome.status == "died":
            return failed_evaluation(
                genotype, FailureCategory.INTERNAL_ERROR, outcome.message, outcome.seconds
            )
        raise RuntimeError(f"The evaluation task failed in its worker:\n{outcome.message}")

    def evaluate(
        self, genotypes: Iterable[Genotype], seeds: Sequence[int] | None = None
    ) -> list[CandidateEvaluation]:
        """Evaluate ``genotypes`` (in order) and return one evaluation per genotype."""
        genotypes = list(genotypes)
        results: dict[int, CandidateEvaluation] = dict(self.evaluate_stream(genotypes, seeds))
        return [results[index] for index in range(len(genotypes))]

    def evaluate_stream(
        self,
        genotypes: Iterable[Genotype],
        seeds: Sequence[int] | None = None,
        max_in_flight: int | None = None,
    ) -> Iterator[tuple[int, CandidateEvaluation]]:
        """Evaluate ``genotypes`` and yield ``(index, evaluation)`` as each one finishes.

        Unlike :meth:`evaluate` no caller waits for the slowest candidate of a batch: every
        worker takes the next genotype as soon as it is done with one, also while the caller
        is busy between two results, so the pool stays busy when evaluation times differ by
        orders of magnitude. Results arrive out of order; ``index`` is the position of the
        genotype in the input. At most ``max_in_flight`` (default: the number of workers)
        candidates are in the workers at a time.
        """
        genotypes = list(genotypes)
        if seeds is None:
            seeds = list(range(len(genotypes)))
        if self._pool is None:
            for index, (genotype, seed) in enumerate(zip(genotypes, seeds, strict=True)):
                yield index, evaluate_genotype(
                    genotype,
                    self.config,
                    self.work_dir,
                    seed,
                    self.proxy_batch,
                    self.calibration_inputs,
                )
            return
        config_dict = self.config.to_dict()
        work_dir = str(self.work_dir)
        # ``_worker_task`` is looked up here, per call, and pickled by reference.
        tasks = [
            (index, _worker_task, (genotype, config_dict, work_dir, seed))
            for index, (genotype, seed) in enumerate(zip(genotypes, seeds, strict=True))
        ]
        for index, outcome in self._pool.run(tasks, max_running=max_in_flight):
            yield index, self._evaluation(genotypes[index], outcome)
