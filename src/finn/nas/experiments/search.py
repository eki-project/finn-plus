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
"""

from __future__ import annotations

import copy
import functools
import json
import optuna
import time
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import TrialState
from pathlib import Path
from typing import TYPE_CHECKING, Any

from finn.nas.cost import cost_model_provenance
from finn.nas.evaluate import CandidateEvaluation, GenotypeEvaluator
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


def search_train_config(space_config: SpaceConfig, search_config: SearchConfig) -> TrainConfig:
    """Recipe of the in-loop training: the defaults of the task with the epochs of the search.

    The seed is a placeholder; every candidate is trained with the seed of its trial.
    """
    from finn.nas.tasks import get_task
    from finn.nas.train import TrainConfig

    defaults = get_task(space_config.task).train_defaults
    return TrainConfig(
        **{**defaults, "epochs": search_config.train_epochs, "seed": search_config.seed}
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


def _evaluate_generation(
    evaluator: GenotypeEvaluator,
    search_config: SearchConfig,
    todo: list[tuple[Trial, Genotype]],
    train: Callable[..., dict[str, Any]] | None,
) -> dict[int, CandidateEvaluation]:
    """Evaluate (and train) the genotypes of ``todo``; return the results by trial number.

    All genotypes are submitted at once and taken in the order they finish, so the workers
    stay busy while the calling process trains a feasible candidate with
    ``train(genotype, seed=...)``. The result does not depend on that order: every seed
    derives from the trial number.
    """
    seeds = [trial_seed(search_config, trial.number) for trial, _ in todo]
    results: dict[int, CandidateEvaluation] = {}
    stream = evaluator.evaluate_stream(
        [genotype for _, genotype in todo], seeds=seeds, max_in_flight=max(1, len(todo))
    )
    for index, evaluation in stream:
        if train is not None and evaluation.result.feasible:
            evaluation.training = train(evaluation.genotype, seed=seeds[index])
        results[todo[index][0].number] = evaluation
    return results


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
) -> dict[str, Any]:
    """Run (or resume) a search until ``search_config.budget`` trials exist; return the summary.

    Every trial, duplicate and failed ones included, counts towards the budget: a converged
    population that keeps proposing known genotypes must not run forever. Duplicates are not
    re-evaluated (nor re-trained) but copy the earlier verdict (``meta["duplicate_of"]``).

    With a ``train:<epochs>`` quality signal every feasible candidate is trained on
    ``train_dataset`` (the dataset of the space's task, ideally already on ``train_device``,
    which defaults to the device the dataset lives on) before its trial is told. The trials
    of a generation are told in trial order once all of them are evaluated, so a run is
    reproducible for its seed regardless of the order in which the workers finish.
    """
    if search_config.needs_proxies and not evaluator_config.compute_proxies:
        raise ValueError("a proxy quality objective needs compute_proxies=True on the evaluator")
    train: Callable[..., dict[str, Any]] | None = None
    train_config: TrainConfig | None = None
    device: str | None = None
    if search_config.train_epochs > 0:
        if train_dataset is None:
            raise ValueError("a train quality objective needs the dataset of the task")
        train_config = search_train_config(space_config, search_config)
        device = str(train_device if train_device is not None else train_dataset.train_x.device)
        train = functools.partial(
            train_candidate, dataset=train_dataset, train_config=train_config, device=device
        )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / RECORDS_FILE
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
    say = progress or (lambda _msg: None)
    sampler = make_sampler(SearchSpace(space_config), search_config)
    study = create_study(search_config, sampler, out_dir)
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
    with GenotypeEvaluator(
        evaluator_config, out_dir / "work", n_workers=n_workers, proxy_batch=proxy_batch
    ) as evaluator:
        while done < search_config.budget:
            generation, batch = _ask_batch(study, sampler, search_config.budget - done)
            # A genotype is evaluated once: not again when an earlier trial of the run had it,
            # and once for the first of several trials of this batch that propose it.
            unique: dict[str, tuple[Trial, Genotype]] = {}
            for trial, genotype in batch:
                if trial.user_attrs["hash"] not in known:
                    unique.setdefault(trial.user_attrs["hash"], (trial, genotype))
            fresh = _evaluate_generation(evaluator, search_config, list(unique.values()), train)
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
    in-loop trainings; duplicates cost nothing. ``run_info`` holds what the records do not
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
