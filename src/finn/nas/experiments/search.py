"""The search experiment: NSGA-II (or random search) over the space through the oracle.

``run_search`` drives an Optuna study generation by generation: the sampler proposes the
genotypes of the rest of the current generation, the
:class:`~finn.nas.evaluate.GenotypeEvaluator` scores them in worker processes (results are
taken as they finish, so no worker waits for the slowest candidate), a ``train:<epochs>``
quality signal trains every feasible candidate in the calling process as soon as its verdict
arrives, and then every trial is told its objective values plus its feasibility, in the form
selected by :class:`~finn.nas.search.SearchConfig`. The study lives in a journal file so a
run can be resumed; every evaluation is additionally appended to a JSON-lines file that the
summary and the later analysis read (the records are self-contained, the journal is not).

A long run protects itself against the ways it can be lost: every in-loop training has a
wall-clock limit, a heartbeat reports what the workers and the calling process are doing
while a generation is evaluated, and after every generation the records and the journal are
copied to an optional checkpoint directory that a later job resumes from
(:mod:`finn.nas.experiments.checkpoint`).
"""

from __future__ import annotations

import contextlib
import copy
import faulthandler
import functools
import json
import optuna
import sys
import threading
import time
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import TrialState
from pathlib import Path
from typing import TYPE_CHECKING, Any

from finn.nas.cost import cost_model_provenance
from finn.nas.evaluate import CandidateEvaluation, GenotypeEvaluator
from finn.nas.experiments.checkpoint import restore_checkpoint, save_checkpoint
from finn.nas.experiments.sampling import append_records, read_records, summarize
from finn.nas.search import (
    SearchConfig,
    hypervolume_2d,
    hypervolume_full,
    infeasible_values,
    make_sampler,
    nondominated,
    objective_values,
    proxy_score,
    quality_score,
    reference_point,
    to_losses,
    violation_of,
)
from finn.nas.space import SearchSpace, genotype_hash

if TYPE_CHECKING:
    import torch
    from collections.abc import Callable
    from optuna.trial import Trial

    from finn.nas.data import ImageDataset
    from finn.nas.evaluate import EvaluatorConfig
    from finn.nas.search import GenotypeSampler
    from finn.nas.space import SpaceConfig
    from finn.nas.space.genotype import Genotype
    from finn.nas.train import TrainConfig

RECORDS_FILE = "records.jsonl"
SUMMARY_FILE = "summary.json"
CONFIG_FILE = "config.json"
JOURNAL_FILE = "study.journal"
STUDY_NAME = "nas_search"
#: Study user attributes that describe the run rather than a trial (kept in the journal so
#: that they survive a resume); they end up in the ``cost`` block of the summary.
RUN_INFO_KEYS = ("wall_seconds", "n_workers", "train_device", "train_device_name")
#: Study user attribute with the state of the sampler's random generator after the last
#: told batch: a resumed run continues the sequence of an uninterrupted one.
SAMPLER_STATE_KEY = "sampler_rng_state"
#: Seconds a training may exceed its time limit before the heartbeat dumps the tracebacks.
TRAIN_OVERDUE_S = 300.0


def create_study(
    search_config: SearchConfig, sampler: GenotypeSampler, out_dir: Path
) -> optuna.Study:
    """Create or reopen the study of ``out_dir`` (journal file storage, resumable)."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = JournalStorage(JournalFileBackend(str(out_dir / JOURNAL_FILE)))
    study = optuna.create_study(
        directions=search_config.directions,
        sampler=sampler,
        storage=storage,
        study_name=STUDY_NAME,
        load_if_exists=True,
    )
    # Trials left running by an interrupted run were never evaluated: close them so they do
    # not linger (they carry no record and therefore do not count towards the budget).
    for trial in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
        study.tell(trial.number, state=TrialState.FAIL)
    return study


def _ask_batch(
    study: optuna.Study, sampler: GenotypeSampler, max_size: int
) -> tuple[int, list[tuple[Trial, dict[str, Any]]]]:
    """Ask the rest of the current generation (at most ``max_size`` trials) and propose.

    All trials are asked before any genotype is proposed and before any of them is told, so
    they belong to one generation and are bred from the same parent population.
    """
    first = study.ask()
    generation = sampler.generation_of(study, first)
    size = min(max_size, sampler.generation_size_left(study, first))
    trials = [first] + [study.ask() for _ in range(size - 1)]
    batch = []
    for trial in trials:
        genotype = sampler.propose(study, trial)
        trial.set_user_attr("genotype", genotype)
        trial.set_user_attr("hash", genotype_hash(genotype))
        trial.set_user_attr("generation", generation)
        batch.append((trial, genotype))
    return generation, batch


def _tell(
    study: optuna.Study,
    search_config: SearchConfig,
    trial: Trial,
    evaluation: CandidateEvaluation,
    generation: int,
) -> None:
    """Store the evaluation on the trial, finish it and fill ``evaluation.meta``."""
    result = evaluation.result
    values = objective_values(search_config, evaluation)
    violation = violation_of(search_config, result)
    trial.set_user_attr("feasible", result.feasible)
    trial.set_user_attr("failure_category", result.failure_category.value)
    trial.set_user_attr("failure_stage", result.failure_stage)
    trial.set_user_attr("resources", result.resources_total)
    trial.set_user_attr("est_fps", result.est_fps)
    trial.set_user_attr("proxies", (evaluation.proxies or {}).get("scores", {}))
    trial.set_user_attr("violation", violation)
    trial.set_user_attr("params", evaluation.params)
    trial.set_user_attr("nodes", evaluation.nodes)
    if evaluation.training is not None:
        trial.set_user_attr("val_acc", quality_score(evaluation, "train"))
    told: list[float] | None
    if values is not None:
        if search_config.feasibility == "constraint":
            trial.set_constraint("violation", 0.0)
        told = values
        study.tell(trial, values)
    elif search_config.feasibility == "constraint":
        trial.set_constraint("violation", violation)
        told = infeasible_values(search_config)
        study.tell(trial, told)
    else:
        told = None
        study.tell(trial, state=TrialState.FAIL)
    evaluation.meta.update(
        {
            "trial": trial.number,
            "generation": generation,
            "violation": violation,
            "values": told,
            "feasible": result.feasible,
        }
    )
    if "seed_architecture" in trial.user_attrs:
        evaluation.meta["seed_architecture"] = trial.user_attrs["seed_architecture"]


def _duplicate_of(original: CandidateEvaluation) -> CandidateEvaluation:
    """Return the record of a genotype proposed again: the earlier verdict, not re-run."""
    return CandidateEvaluation(
        genotype=copy.deepcopy(original.genotype),
        hash=original.hash,
        result=copy.deepcopy(original.result),
        proxies=copy.deepcopy(original.proxies),
        training=copy.deepcopy(original.training),
        params=original.params,
        nodes=original.nodes,
        seconds=0.0,
        meta={"duplicate_of": original.meta.get("trial")},
    )


def trial_seed(search_config: SearchConfig, trial_number: int) -> int:
    """Seed of the oracle evaluation and of the training of trial ``trial_number``."""
    return search_config.seed * 100003 + trial_number


def search_train_config(
    space_config: SpaceConfig, search_config: SearchConfig, max_seconds: float | None = None
) -> TrainConfig:
    """Recipe of the in-loop training: the defaults of the task with the epochs of the search.

    The seed is a placeholder; every candidate is trained with the seed of its trial.
    ``max_seconds`` is the wall-clock limit of one training (``None`` or 0: none).
    """
    from finn.nas.tasks import get_task
    from finn.nas.train import TrainConfig

    defaults = get_task(space_config.task).train_defaults
    return TrainConfig(
        **{
            **defaults,
            "epochs": search_config.train_epochs,
            "seed": search_config.seed,
            "max_seconds": max_seconds if max_seconds and max_seconds > 0 else None,
        }
    )


def train_candidate(
    genotype: Genotype,
    dataset: ImageDataset,
    train_config: TrainConfig,
    device: torch.device | str,
    seed: int,
) -> dict[str, Any]:
    """Train one candidate from scratch and return its ``TrainResult.to_dict()``.

    Built and trained exactly as the ground truth does
    (:func:`finn.nas.experiments.ground_truth.train_genotype`), with ``seed`` for both the
    initial weights and the training. A candidate that cannot be trained never ends the
    search: the error is recorded in the result.
    """
    import torch
    from dataclasses import replace

    from finn.nas.experiments import ground_truth
    from finn.nas.train import TrainResult

    t_start = time.perf_counter()
    try:
        result = ground_truth.train_genotype(
            genotype, dataset, replace(train_config, seed=seed), device, seed
        )
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as exc:
        result = TrainResult(
            error=f"{type(exc).__name__}: {exc}"[:500], seconds=time.perf_counter() - t_start
        )
    if result.error is not None and torch.device(device).type == "cuda":
        torch.cuda.empty_cache()  # e.g. after an out-of-memory error of one large candidate
    return result.to_dict()


def _device_name(device: str) -> str:
    """Return a readable name of the training device (the GPU model for CUDA devices)."""
    import torch

    if torch.device(device).type == "cuda":
        return str(torch.cuda.get_device_name(torch.device(device)))
    return device


class Heartbeat:
    """Status lines while a generation is evaluated, so that a stall shows in the log.

    A background thread calls ``say`` every ``interval_s`` seconds between :meth:`begin` and
    :meth:`end` with: the oracle results that arrived, the candidates trained, what the
    workers are doing (``status()``, e.g. ``GenotypeEvaluator.status``) and whether the
    calling process is training (which trial, since when). A training that is
    ``TRAIN_OVERDUE_S`` over its limit of ``train_limit_s`` cannot be stopped from here (it is
    not between two batches), so the tracebacks of all threads are written to stderr once.

    With ``watchdog`` the C-level ``faulthandler`` timer is re-armed at every beat: should the
    beats themselves stop for more than two intervals (the calling process hangs in native
    code without releasing the interpreter lock), the tracebacks are dumped from there.
    """

    def __init__(
        self,
        say: Callable[[str], None],
        status: Callable[[], dict[str, Any]] | None = None,
        interval_s: float = 300.0,
        train_limit_s: float | None = None,
        watchdog: bool = False,
    ) -> None:
        """Create the heartbeat; its thread starts with the first generation."""
        self.say = say
        self.status = status
        self.interval_s = interval_s
        self.train_limit_s = train_limit_s
        self.watchdog = watchdog
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._generation: int | None = None
        self._total = 0
        self._results = 0
        self._trained = 0
        self._training: tuple[int, str, float] | None = None
        self._dumped = False

    def begin(self, generation: int, total: int) -> None:
        """Start reporting on a generation with ``total`` candidates to evaluate."""
        with self._lock:
            self._generation, self._total = generation, total
            self._results = self._trained = 0
            self._training = None
        if self._thread is None and self.interval_s > 0:
            self._arm_watchdog()
            self._thread = threading.Thread(target=self._run, name="nas-heartbeat", daemon=True)
            self._thread.start()

    def oracle_result(self) -> None:
        """Count one oracle result that arrived."""
        with self._lock:
            self._results += 1

    def training_started(self, trial: int, ghash: str) -> None:
        """Note that the calling process starts to train the candidate of ``trial``."""
        with self._lock:
            self._training = (trial, ghash, time.monotonic())
            self._dumped = False

    def training_finished(self) -> None:
        """Note that the training of the calling process ended."""
        with self._lock:
            self._training = None
            self._trained += 1

    def end(self) -> None:
        """Stop reporting until the next generation begins."""
        with self._lock:
            self._generation = None

    def close(self) -> None:
        """Stop the thread (and the watchdog timer)."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)
            self._thread = None
        if self.watchdog:
            with contextlib.suppress(Exception):
                faulthandler.cancel_dump_traceback_later()

    def line(self) -> str | None:
        """Return the status line of the generation in progress, ``None`` between two."""
        now = time.monotonic()
        with self._lock:
            if self._generation is None:
                return None
            text = (
                f"generation {self._generation} in progress: {self._results}/{self._total} "
                f"oracle results, {self._trained} trained"
            )
            training = self._training
        if self.status is not None:
            with contextlib.suppress(Exception):
                workers = self.status()
                text += (
                    f"; workers: {workers['running']} running "
                    f"(longest for {workers['longest_running_s']:.0f} s), "
                    f"{workers['queued']} queued, {workers['timeouts']} killed at the deadline, "
                    f"{workers['deaths']} died so far"
                )
        if training is None:
            return text + "; main process: waiting for oracle results"
        trial, ghash, since = training
        text += f"; main process: training trial {trial} ({ghash[:16]}) for {now - since:.0f} s"
        if self.train_limit_s is not None and now - since > self.train_limit_s:
            text += f", over its limit of {self.train_limit_s:.0f} s"
        return text

    def _overdue(self) -> bool:
        """Tell (once per training) whether the training is far over its time limit."""
        with self._lock:
            if self._training is None or self.train_limit_s is None or self._dumped:
                return False
            overdue = time.monotonic() - self._training[2] > self.train_limit_s + TRAIN_OVERDUE_S
            self._dumped = overdue
            return overdue

    def _arm_watchdog(self) -> None:
        """(Re-)arm the timer that dumps the tracebacks if the beats stop."""
        if self.watchdog:
            with contextlib.suppress(Exception):
                faulthandler.dump_traceback_later(2 * self.interval_s + 60.0, file=sys.stderr)

    def _run(self) -> None:
        """Body of the heartbeat thread."""
        while not self._stop.wait(self.interval_s):
            self._arm_watchdog()
            with contextlib.suppress(Exception):
                text = self.line()
                if text is not None:
                    self.say(text)
                if self._overdue():
                    self.say("the training does not stop at its time limit; tracebacks on stderr")
                    faulthandler.dump_traceback(file=sys.stderr, all_threads=True)


def _evaluate_generation(
    evaluator: GenotypeEvaluator,
    search_config: SearchConfig,
    todo: list[tuple[Trial, Genotype]],
    train: Callable[..., dict[str, Any]] | None,
    heartbeat: Heartbeat | None = None,
) -> dict[int, CandidateEvaluation]:
    """Evaluate (and train) the genotypes of ``todo``; return the results by trial number.

    All genotypes are submitted at once and taken in the order they finish, so the workers
    stay busy while the calling process trains a feasible candidate with
    ``train(genotype, seed=...)``. The result does not depend on that order: every seed
    derives from the trial number. ``heartbeat`` is told about every result and training.
    """
    seeds = [trial_seed(search_config, trial.number) for trial, _ in todo]
    results: dict[int, CandidateEvaluation] = {}
    stream = evaluator.evaluate_stream(
        [genotype for _, genotype in todo], seeds=seeds, max_in_flight=max(1, len(todo))
    )
    for index, evaluation in stream:
        trial = todo[index][0]
        if heartbeat is not None:
            heartbeat.oracle_result()
        if train is not None and evaluation.result.feasible:
            if heartbeat is not None:
                heartbeat.training_started(trial.number, evaluation.hash)
            try:
                evaluation.training = train(evaluation.genotype, seed=seeds[index])
            finally:
                if heartbeat is not None:
                    heartbeat.training_finished()
        results[trial.number] = evaluation
    return results


def run_identity(space_config: SpaceConfig, search_config: SearchConfig) -> dict[str, Any]:
    """Return what makes two sessions one search run: the space, the search but its budget."""
    search = search_config.to_dict()
    search.pop("budget", None)
    return {"space": space_config.to_dict(), "search": search}


def run_search(
    space_config: SpaceConfig,
    evaluator_config: EvaluatorConfig,
    search_config: SearchConfig,
    out_dir: str | Path,
    n_workers: int = 1,
    proxy_batch: tuple[torch.Tensor, torch.Tensor] | None = None,
    progress: Callable[[str], None] | None = None,
    train_dataset: ImageDataset | None = None,
    train_device: torch.device | str | None = None,
    train_max_seconds: float | None = 1800.0,
    checkpoint_dir: str | Path | None = None,
    heartbeat_s: float = 300.0,
    watchdog: bool = False,
) -> dict[str, Any]:
    """Run (or resume) a search until ``search_config.budget`` trials exist; return the summary.

    Every trial, duplicate and failed ones included, counts towards the budget: a converged
    population that keeps proposing known genotypes must not run forever. Duplicates are not
    re-evaluated (nor re-trained) but copy the earlier verdict (``meta["duplicate_of"]``).

    With a ``train:<epochs>`` quality signal every feasible candidate is trained on
    ``train_dataset`` (the dataset of the space's task, ideally already on ``train_device``,
    which defaults to the device the dataset lives on) before its trial is told. The trials
    of a generation are told in trial order once all of them are evaluated, so a run is
    reproducible for its seed regardless of the order in which the workers finish. One
    training is limited to ``train_max_seconds`` of wall-clock time (``None`` or 0: no limit):
    an aborted training keeps the candidate feasible with the best accuracy of the epochs it
    finished (the missing-quality sentinel if none did) and is recorded as an error.

    With ``checkpoint_dir`` the records, the journal and the configuration are copied there
    after every told batch (:mod:`finn.nas.experiments.checkpoint`), and a run whose output
    directory holds no more records than the checkpoint starts from the checkpoint: a job
    that was killed is continued by the next one, which then proposes the very trials the
    killed one would have. While a generation is evaluated ``progress`` gets a status line every
    ``heartbeat_s`` seconds (0: never), see :class:`Heartbeat` (also for ``watchdog``).
    """
    if search_config.needs_proxies and not evaluator_config.compute_proxies:
        raise ValueError("a proxy quality objective needs compute_proxies=True on the evaluator")
    train: Callable[..., dict[str, Any]] | None = None
    train_config: TrainConfig | None = None
    device: str | None = None
    if search_config.train_epochs > 0:
        if train_dataset is None:
            raise ValueError("a train quality objective needs the dataset of the task")
        train_config = search_train_config(space_config, search_config, train_max_seconds)
        device = str(train_device if train_device is not None else train_dataset.train_x.device)
        train = functools.partial(
            train_candidate, dataset=train_dataset, train_config=train_config, device=device
        )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / RECORDS_FILE
    say = progress or (lambda _msg: None)
    identity = run_identity(space_config, search_config)
    if checkpoint_dir is not None:
        # Also when the output directory is level with the checkpoint: its journal may hold
        # the trials of an interrupted generation, the one of the checkpoint does not.
        restored = restore_checkpoint(
            checkpoint_dir, out_dir, RECORDS_FILE, identity, when_level=True
        )
        if restored is not None:
            say(
                f"restored {restored['records']} trials from the checkpoint of "
                f"{restored['timestamp']} in {checkpoint_dir}"
            )
    (out_dir / CONFIG_FILE).write_text(
        json.dumps(
            {
                "space": space_config.to_dict(),
                "evaluator": evaluator_config.to_dict(),
                "search": search_config.to_dict(),
                "n_workers": n_workers,
                "cost_models": cost_model_provenance(evaluator_config.oracle),
                "train": train_config.to_dict() if train_config is not None else None,
                "train_device": device,
            },
            indent=2,
        )
    )
    sampler = make_sampler(SearchSpace(space_config), search_config)
    study = create_study(search_config, sampler, out_dir)
    if SAMPLER_STATE_KEY in study.user_attrs:
        version, internal, gauss_next = study.user_attrs[SAMPLER_STATE_KEY]
        sampler.rng.setstate((version, tuple(internal), gauss_next))
    existing = read_records(records_path)
    known: dict[str, CandidateEvaluation] = {}
    for evaluation in existing:
        known.setdefault(evaluation.hash, evaluation)
    done = len(existing)
    say(f"{done} of {search_config.budget} trials exist, {len(known)} distinct genotypes")
    wall_before = float(study.user_attrs.get("wall_seconds", 0.0))
    if done < search_config.budget:
        study.set_user_attr("n_workers", n_workers)
        if device is not None:
            study.set_user_attr("train_device", device)
            study.set_user_attr("train_device_name", _device_name(device))
    t_start = time.perf_counter()
    evaluated = 0
    batches = 0

    def checkpoint(generation: int | None) -> None:
        """Copy the consistent state of the run to the checkpoint directory.

        A checkpoint that cannot be written (full or unreachable file system) is reported
        and skipped: the run it protects goes on, and the previous checkpoint stays valid.
        """
        if checkpoint_dir is None:
            return
        state = {
            "kind": "search",
            "records_file": RECORDS_FILE,
            "records": done,
            "trials": done,
            "budget": search_config.budget,
            "generation": generation,
            "run": identity,
        }
        files = [records_path, out_dir / JOURNAL_FILE, out_dir / CONFIG_FILE]
        try:
            save_checkpoint(checkpoint_dir, [*files, out_dir / SUMMARY_FILE], state)
        except OSError as exc:
            say(f"WARNING: no checkpoint after {done} trials: {type(exc).__name__}: {exc}")

    with contextlib.ExitStack() as stack:
        evaluator = stack.enter_context(
            GenotypeEvaluator(
                evaluator_config, out_dir / "work", n_workers=n_workers, proxy_batch=proxy_batch
            )
        )
        heartbeat = Heartbeat(
            say,
            getattr(evaluator, "status", None),
            heartbeat_s,
            train_config.max_seconds if train_config is not None else None,
            watchdog,
        )
        stack.callback(heartbeat.close)
        while done < search_config.budget:
            generation, batch = _ask_batch(study, sampler, search_config.budget - done)
            # A genotype is evaluated once: not again when an earlier trial of the run had it,
            # and once for the first of several trials of this batch that propose it.
            unique: dict[str, tuple[Trial, Genotype]] = {}
            for trial, genotype in batch:
                if trial.user_attrs["hash"] not in known:
                    unique.setdefault(trial.user_attrs["hash"], (trial, genotype))
            heartbeat.begin(generation, len(unique))
            try:
                fresh = _evaluate_generation(
                    evaluator, search_config, list(unique.values()), train, heartbeat
                )
            finally:
                heartbeat.end()
            records = []
            for trial, _ in batch:
                evaluation = fresh.get(trial.number)
                if evaluation is None:
                    evaluation = _duplicate_of(known[trial.user_attrs["hash"]])
                _tell(study, search_config, trial, evaluation, generation)
                known.setdefault(evaluation.hash, evaluation)
                records.append(evaluation)
            append_records(records_path, records)
            done += len(records)
            evaluated += len(fresh)
            batches += 1
            elapsed = time.perf_counter() - t_start
            study.set_user_attr("wall_seconds", wall_before + elapsed)
            version, internal, gauss_next = sampler.rng.getstate()
            study.set_user_attr(SAMPLER_STATE_KEY, [version, list(internal), gauss_next])
            checkpoint(generation)
            feasible = sum(e.result.feasible for e in records)
            trained = [e.training for e in fresh.values() if e.training is not None]
            training = ""
            if train is not None:
                seconds = sum(float(t.get("seconds") or 0.0) for t in trained)
                training = f", {len(trained)} trained in {seconds:.0f} s"
            say(
                f"generation {generation}: {done}/{search_config.budget} trials, "
                f"{feasible}/{len(records)} feasible in this batch "
                f"({len(records) - len(fresh)} duplicates){training}, "
                f"{elapsed / max(1, evaluated):.2f} s per evaluation"
            )
    if batches:  # including the shutdown of the worker pool
        study.set_user_attr("wall_seconds", wall_before + time.perf_counter() - t_start)
    run_info = {key: study.user_attrs[key] for key in RUN_INFO_KEYS if key in study.user_attrs}
    summary = summarize_search(search_config, read_records(records_path), run_info)
    (out_dir / SUMMARY_FILE).write_text(json.dumps(summary, indent=2))
    if batches:  # the finished run, summary included
        checkpoint(summary["generations"][-1]["generation"] if summary["generations"] else None)
    return summary


def pareto_front(
    search_config: SearchConfig, records: list[CandidateEvaluation]
) -> list[dict[str, Any]]:
    """Return the non-dominated feasible records (one per genotype) with their essentials."""
    feasible: dict[str, CandidateEvaluation] = {}
    for record in records:
        if record.result.feasible and record.meta.get("values") is not None:
            feasible.setdefault(record.hash, record)
    entries = list(feasible.values())
    losses = [to_losses(e.meta["values"], search_config.directions) for e in entries]
    front = []
    for index in nondominated(losses):
        record = entries[index]
        front.append(
            {
                "trial": record.meta["trial"],
                "hash": record.hash,
                "values": record.meta["values"],
                "resources": record.result.resources_total,
                "est_fps": record.result.est_fps,
                "proxy": proxy_score(record, search_config.proxy),
                "quality": quality_score(record, search_config.quality_spec),
                "val_acc": quality_score(record, "train") if record.training else None,
                "params": record.params,
                "nodes": record.nodes,
            }
        )
    return sorted(front, key=lambda e: e["trial"])


def hypervolume_history(
    search_config: SearchConfig, records: list[CandidateEvaluation]
) -> dict[str, Any]:
    """Hypervolume of the feasible trials up to each generation (cumulative).

    The 2-D projection is proxy vs. LUT when both are objectives, otherwise the first two
    objectives; its hypervolume is exact. The full-dimensional one uses Optuna's private
    hypervolume code and is ``None`` when that is not usable. The reference point is fixed
    from all feasible trials of the run (:func:`finn.nas.search.reference_point`) so the
    history is monotone and comparable across generations of one run.
    """
    objectives = search_config.objectives
    pair = ["proxy", "LUT"] if {"proxy", "LUT"} <= set(objectives) else objectives[:2]
    pair_index = [objectives.index(name) for name in pair]
    feasible = [r for r in records if r.result.feasible and r.meta.get("values") is not None]
    losses = [to_losses(r.meta["values"], search_config.directions) for r in feasible]
    generations = [r.meta["generation"] for r in feasible]
    reference = reference_point(losses) if losses else [1.0] * len(objectives)
    reference_2d = [reference[i] for i in pair_index]
    history_2d: list[float] = []
    history_full: list[float | None] = []
    last_generation = max((r.meta["generation"] for r in records), default=-1)
    for generation in range(last_generation + 1):
        so_far = [p for p, g in zip(losses, generations, strict=True) if g <= generation]
        history_2d.append(
            hypervolume_2d([[p[i] for i in pair_index] for p in so_far], reference_2d)
        )
        history_full.append(
            hypervolume_full(so_far, reference) if len(objectives) > 2 else history_2d[-1]
        )
    return {
        "objectives_2d": pair,
        "reference_point": dict(zip(objectives, reference, strict=True)),
        "per_generation_2d": history_2d,
        "per_generation_full": history_full,
    }


def cost_summary(
    records: list[CandidateEvaluation], run_info: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Compute spent by a run: oracle CPU time, training time and, if known, wall time.

    ``oracle_cpu_seconds`` adds up the evaluation times of the candidates that were really
    evaluated (each in a single-threaded worker, proxies included), ``train_seconds`` their
    in-loop trainings (``train_failed`` of them ended with an error or diverged,
    ``train_timed_out`` of those at the time limit); duplicates cost nothing. ``run_info``
    holds what the records do not
    know (the ``RUN_INFO_KEYS`` kept on the study): the wall time accumulated over all
    sessions of the run, the worker count and the training device. ``pool_utilization`` is
    the share of the worker time (wall time times workers) spent evaluating.
    """
    info = run_info or {}
    evaluated = [r for r in records if "duplicate_of" not in r.meta]
    trainings = [r.training for r in evaluated if r.training is not None]
    oracle_seconds = sum(r.seconds for r in evaluated)
    wall = info.get("wall_seconds")
    workers = info.get("n_workers")
    return {
        "trials": len(records),
        "evaluated": len(evaluated),
        "trained": len(trainings),
        "train_failed": sum(bool(t.get("error") or t.get("diverged")) for t in trainings),
        "train_timed_out": sum(bool(t.get("timed_out")) for t in trainings),
        "oracle_cpu_seconds": oracle_seconds,
        "train_seconds": sum(float(t.get("seconds") or 0.0) for t in trainings),
        "wall_seconds": wall,
        "n_workers": workers,
        "pool_utilization": oracle_seconds / (wall * workers) if wall and workers else None,
        "train_device": info.get("train_device"),
        "train_device_name": info.get("train_device_name"),
    }


def summarize_search(
    search_config: SearchConfig,
    records: list[CandidateEvaluation],
    run_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Per-generation feasibility, the overall rates, the front, hypervolumes and the cost.

    ``run_info`` (see :func:`cost_summary`) is only known to the run itself; a summary that
    is recomputed from the records alone has no wall time.
    """
    by_generation: dict[int, list[CandidateEvaluation]] = {}
    for record in records:
        by_generation.setdefault(record.meta["generation"], []).append(record)
    seen_feasible: set[str] = set()
    generations = []
    for generation in sorted(by_generation):
        group = by_generation[generation]
        feasible = [r for r in group if r.result.feasible]
        new_hashes = {r.hash for r in feasible} - seen_feasible
        seen_feasible |= new_hashes
        generations.append(
            {
                "generation": generation,
                "trials": len(group),
                "feasible": len(feasible),
                "feasibility_rate": len(feasible) / len(group),
                "mean_violation": sum(r.meta["violation"] for r in group) / len(group),
                "new_feasible_hashes": len(new_hashes),
                "duplicates": sum("duplicate_of" in r.meta for r in group),
            }
        )
    front = pareto_front(search_config, records)
    return {
        "search": search_config.to_dict(),
        "count": len(records),
        "feasible": sum(r.result.feasible for r in records),
        "feasibility_rate": (
            sum(r.result.feasible for r in records) / len(records) if records else float("nan")
        ),
        "distinct_feasible": len(seen_feasible),
        "duplicates": sum("duplicate_of" in r.meta for r in records),
        "generations": generations,
        "pareto_front_size": len(front),
        "pareto_front": front,
        "hypervolume": hypervolume_history(search_config, records),
        "cost": cost_summary(records, run_info),
        "evaluations": summarize([r for r in records if "duplicate_of" not in r.meta]),
    }
