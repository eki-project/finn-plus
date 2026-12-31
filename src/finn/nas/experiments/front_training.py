"""Post-search training of the Pareto fronts by successive halving (``finn nas train-fronts``).

A search optimizes a cheap quality signal; what counts is the accuracy of its picks after
training. Training every front member of every arm to convergence is not affordable, so the
candidates are trained in stages of increasing fidelity and decreasing number:

1. every member of the union of the arms' Pareto fronts (plus a stratified sample of random
   feasible candidates as the baseline) for a few epochs,
2. per arm the best of them, spread over the whole cost range, for a medium number of epochs,
3. optionally the accuracy/cost Pareto members of stage 2 with a long schedule.

The seed architectures a seeded search started from (records marked ``seed_architecture``)
form the arm ``seed_architecture`` and are trained in every stage, whether a front kept them
or not: they are the hand-designed reference the searched candidates are compared with.

Every stage is a fresh training from scratch with its own one-cycle schedule: the accuracy
after three epochs of a thirty-epoch schedule is not a three-epoch result. Each stage writes
a directory in the layout of ``finn nas groundtruth`` (``training.jsonl``, ``summary.json``,
``config.json``), so the ground-truth and outcome reports read a stage as they read a
ground-truth run; the rows additionally carry the stage, the arms a candidate came from and
the training seconds. See ``README.md`` next to this module for the layout.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from finn.nas.experiments.ground_truth import (
    CONFIG_FILE,
    SUMMARY_FILE,
    TRAINING_FILE,
    GroundTruthConfig,
    rank_correlations,
    select_candidates,
)
from finn.nas.experiments.sampling import RECORDS_FILE as SAMPLING_RECORDS_FILE
from finn.nas.experiments.sampling import read_records
from finn.nas.train import TrainConfig, TrainResult, train

if TYPE_CHECKING:
    import torch
    from collections.abc import Callable, Sequence

    from finn.nas.data import ImageDataset
    from finn.nas.evaluate import CandidateEvaluation

#: Sub-directory of every stage inside the output directory.
STAGE_DIRS = {1: "stage1", 2: "stage2", 3: "stage3"}
CANDIDATES_FILE = "candidates.jsonl"
#: Arm name of the random feasible candidates drawn from a sampling run.
BASELINE_ARM = "baseline"
#: Arm name of the seed architectures of seeded search runs (the hand-designed references).
REFERENCE_ARM = "seed_architecture"
SEARCH_RECORDS_FILE = "records.jsonl"
#: Fields of a ``TrainConfig`` that make two trainings "the same recipe" (the epoch count,
#: the seed and the evaluation settings do not).
RECIPE_FIELDS = (
    "batch_size",
    "lr",
    "warmup_fraction",
    "weight_decay",
    "label_smoothing",
    "logit_scale",
    "augment",
)


@dataclass
class FrontTrainingConfig:
    """Protocol of the post-search training (JSON round trip via ``to_dict``/``from_dict``)."""

    #: Stage 1: epochs every candidate is trained for.
    epochs_all: int = 3
    #: Stage 2: epochs of the best ``top`` candidates per arm (0 ends after stage 1).
    epochs_top: int = 30
    top: int = 100
    #: Stage 3: epochs of the best ``final`` candidates of the union (0: no stage 3).
    epochs_final: int = 0
    final: int = 20
    #: Random feasible candidates drawn from the sampling run(s) as the baseline arm.
    baseline: int = 100
    #: Log-spaced estimated-LUT bins the stage-2 selection of an arm is spread over.
    lut_bins: int = 10
    seed: int = 0
    task: str = "cifar10"
    #: The recipe shared by all stages; its ``epochs`` and ``seed`` are set per stage.
    train: TrainConfig = field(default_factory=TrainConfig)
    #: Take the in-loop training of a ``train:<epochs>`` arm as the stage-1 result when it
    #: ran at least ``epochs_all`` epochs with the same recipe.
    reuse: bool = True
    #: Train candidates again whose earlier training of a stage ended with an error.
    retry_failed: bool = False
    #: Keep at most this many candidates per arm (0: all); for smoke runs only.
    limit: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FrontTrainingConfig:
        """Reconstruct from :meth:`to_dict` output."""
        data = dict(data)
        data["train"] = TrainConfig(**data["train"])
        return cls(**data)

    def epochs_of(self, stage: int) -> int:
        """Epochs of ``stage`` (0: the stage does not run)."""
        if stage == 1:
            return self.epochs_all
        if stage == 2:
            return self.epochs_top if self.top > 0 else 0
        return self.epochs_final if self.final > 0 and self.epochs_of(2) > 0 else 0

    def recipe(self, stage: int) -> TrainConfig:
        """Return the training configuration of ``stage``."""
        return replace(self.train, epochs=self.epochs_of(stage), seed=self.seed)


@dataclass
class RunInput:
    """One input run: a search run (an arm) or a sampling run (the baseline)."""

    name: str
    kind: str  # "search" | "sampling"
    directory: Path
    records: list[CandidateEvaluation]
    config: dict[str, Any]
    #: Hashes of the Pareto front in trial order (search runs only).
    front: list[str] = field(default_factory=list)

    @property
    def task(self) -> str | None:
        """Task of the run's search space, if its configuration names one."""
        return (self.config.get("space") or {}).get("task")

    @property
    def train_epochs(self) -> int:
        """Epochs of the in-loop training of a ``train:<epochs>`` search (0 otherwise)."""
        search = self.config.get("search") or {}
        quality = search.get("quality") or ""
        kind, _, arg = quality.partition(":")
        return int(arg) if kind == "train" and arg.isdigit() else 0

    @property
    def resource_budget(self) -> dict[str, float]:
        """The explicit resource budget of the run's oracle (``{}`` without one)."""
        oracle = (self.config.get("evaluator") or {}).get("oracle") or {}
        return dict(oracle.get("resource_budget") or {})


@dataclass
class Candidate:
    """A network to train: its record, the arms it belongs to and a reusable training."""

    record: CandidateEvaluation
    arms: list[str] = field(default_factory=list)
    #: In-loop training result that stands in for stage 1, with the arm it comes from.
    inloop: dict[str, Any] | None = None
    inloop_arm: str | None = None
    inloop_epochs: int = 0

    @property
    def hash(self) -> str:
        """Genotype hash of the candidate."""
        return self.record.hash

    @property
    def lut(self) -> float:
        """Estimated LUTs under the cost model the candidate's run optimized (NaN if missing)."""
        value = self.record.result.resources_total.get("LUT")
        return float(value) if isinstance(value, (int, float)) else math.nan


# --- inputs --------------------------------------------------------------------------------


def parse_run(spec: str | Path | tuple[str | None, str | Path]) -> tuple[str | None, Path]:
    """Split ``NAME=DIR`` (or a plain directory, or a ``(name, dir)`` pair) into its parts."""
    if isinstance(spec, tuple):
        return spec[0], Path(spec[1])
    text = str(spec)
    if "=" in text and not Path(text).exists():
        name, _, directory = text.partition("=")
        return name, Path(directory)
    return None, Path(text)


def load_run(directory: str | Path, name: str | None = None) -> RunInput:
    """Load a search run (``records.jsonl``) or a sampling run (``samples.jsonl``).

    The arm name of a search run is its directory name without the ``search_`` prefix, that
    of a sampling run :data:`BASELINE_ARM`; ``name`` overrides either. The front of a search
    run is read from its ``summary.json`` and recomputed from the records when the summary is
    missing, behind the records or has no front.
    """
    directory = Path(directory)
    config_path = directory / "config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    if not (directory / SEARCH_RECORDS_FILE).exists():
        records = read_records(directory / SAMPLING_RECORDS_FILE)
        if not records:
            raise ValueError(f"{directory} has neither search records nor samples")
        return RunInput(name or BASELINE_ARM, "sampling", directory, records, config)
    from finn.nas.experiments.report_search import load_search
    from finn.nas.experiments.search import pareto_front

    run = load_search(directory)
    front = run.summary.get("pareto_front")
    if front is None:
        front = pareto_front(run.config, run.records)
    return RunInput(
        name or run.name,
        "search",
        directory,
        run.records,
        config,
        [entry["hash"] for entry in sorted(front, key=lambda e: e.get("trial", 0))],
    )


def inloop_recipe(run_config: dict[str, Any], training: dict[str, Any]) -> dict[str, Any] | None:
    """Return the recipe of a search run's in-loop training, as far as the run recorded one.

    Looked up on the training result itself (``config``) and in the run configuration
    (``train``, ``search.train``); ``None`` when the run does not say.
    """
    sources = (
        training.get("config"),
        run_config.get("train"),
        (run_config.get("search") or {}).get("train"),
    )
    for source in sources:
        if isinstance(source, dict):
            return source
    return None


def reusable_training(
    record: CandidateEvaluation,
    run: RunInput,
    recipe: TrainConfig,
    default_recipe: TrainConfig,
) -> dict[str, Any] | None:
    """Return the in-loop training of ``record`` if it can stand in for one with ``recipe``.

    It can when it finished without error or divergence, ran at least ``recipe.epochs``
    epochs and used the same recipe (:data:`RECIPE_FIELDS`). A run that did not record its
    recipe is assumed to have trained with the task's defaults (``default_recipe``).
    """
    training = record.training
    if not training or training.get("error") is not None or training.get("diverged"):
        return None
    accuracy = training.get("best_val_acc")
    if not isinstance(accuracy, (int, float)) or not math.isfinite(accuracy):
        return None
    if int(training.get("epochs_run") or 0) < recipe.epochs:
        return None
    recorded = inloop_recipe(run.config, training) or asdict(default_recipe)
    if any(k in recorded and recorded[k] != getattr(recipe, k) for k in RECIPE_FIELDS):
        return None
    return training


def collect_candidates(
    runs: Sequence[RunInput],
    config: FrontTrainingConfig,
    default_recipe: TrainConfig | None = None,
) -> list[Candidate]:
    """Collect the candidates to train, one per genotype, with the arms each belongs to.

    Search runs contribute their Pareto fronts (in the order of the runs, each front in trial
    order), sampling runs a stratified sample of ``config.baseline`` feasible candidates
    spread over the parameter-count range (the ``stratified`` selection of ``finn nas
    groundtruth``; sampling runs of the same arm name are pooled). The seed architectures of
    seeded search runs that have a LUT estimate join the arm :data:`REFERENCE_ARM`, on a
    front or not and regardless of ``config.limit``.
    """
    default_recipe = default_recipe or TrainConfig()
    stage1 = config.recipe(1)
    candidates: dict[str, Candidate] = {}

    def add(record: CandidateEvaluation, arm: str, run: RunInput) -> None:
        """Put ``record`` of ``run`` into ``arm``, with its reusable in-loop training."""
        candidate = candidates.setdefault(record.hash, Candidate(record))
        if arm not in candidate.arms:
            candidate.arms.append(arm)
        if config.reuse and candidate.inloop is None:
            training = reusable_training(record, run, stage1, default_recipe)
            if training is not None:
                candidate.inloop = training
                candidate.inloop_arm = run.name
                candidate.inloop_epochs = run.train_epochs or int(training["epochs_run"])

    for run in (r for r in runs if r.kind == "search"):
        first: dict[str, CandidateEvaluation] = {}
        for record in run.records:
            known = first.get(record.hash)
            if known is None or (
                "duplicate_of" in known.meta and "duplicate_of" not in record.meta
            ):
                first[record.hash] = record
        wanted = [h for h in dict.fromkeys(run.front) if h in first]
        for ghash in wanted[: config.limit] if config.limit else wanted:
            add(first[ghash], run.name, run)
        for record in first.values():
            if record.meta.get("seed_architecture") and math.isfinite(Candidate(record).lut):
                add(record, REFERENCE_ARM, run)
    pools: dict[str, list[CandidateEvaluation]] = {}
    for run in (r for r in runs if r.kind == "sampling"):
        pools.setdefault(run.name, []).extend(run.records)
    for name, records in pools.items():
        count = min(config.baseline, config.limit) if config.limit else config.baseline
        if count <= 0:
            continue
        selection = GroundTruthConfig(
            count=count,
            selection="stratified",
            require_proxies=any(r.proxies for r in records if r.result.feasible),
        )
        for record in select_candidates(records, selection):
            candidate = candidates.setdefault(record.hash, Candidate(record))
            if name not in candidate.arms:
                candidate.arms.append(name)
    return list(candidates.values())


def arm_names(candidates: Sequence[Candidate]) -> list[str]:
    """Return the arms of ``candidates`` in order of first appearance."""
    return list(dict.fromkeys(arm for c in candidates for arm in c.arms))


# --- selection -----------------------------------------------------------------------------


def _by_accuracy(item: tuple[str, float, float]) -> tuple[float, float, str]:
    """Sort key: most accurate first, then cheapest, then by hash (a total order)."""
    return (-item[2], item[1] if math.isfinite(item[1]) else math.inf, item[0])


def stratified_top(
    items: Sequence[tuple[str, float, float]], count: int, bins: int = 10
) -> list[str]:
    """Choose the ``count`` best of ``items`` (hash, LUTs, accuracy) spread over the LUT range.

    The LUT range of the items is cut into ``bins`` log-spaced bins. The selection takes the
    best candidate of every bin, then the second best of every bin, and so on, until ``count``
    are chosen; when a round would exceed ``count`` the most accurate of that round are
    taken. A bin with few candidates therefore passes its share on to the others, and the
    selection covers the cost range instead of only the most accurate (largest) networks.
    Deterministic: ties are broken by LUTs, then by hash.
    """
    items = list(items)
    if count <= 0:
        return []
    if count >= len(items):
        return [item[0] for item in items]
    luts = [lut for _, lut, _ in items if math.isfinite(lut) and lut > 0]
    lo, hi = (min(luts), max(luts)) if luts else (1.0, 1.0)
    bins = max(1, bins)
    span = math.log(hi / lo) if hi > lo else 0.0
    binned: list[list[tuple[str, float, float]]] = [[] for _ in range(bins)]
    for item in items:
        lut = item[1]
        if span <= 0 or not math.isfinite(lut) or lut <= 0:
            index = 0
        else:
            index = min(bins - 1, int(bins * math.log(lut / lo) / span))
        binned[index].append(item)
    for members in binned:
        members.sort(key=_by_accuracy)
    selected: list[str] = []
    depth = 0
    while len(selected) < count:
        layer = [members[depth] for members in binned if depth < len(members)]
        if not layer:
            break
        if len(layer) > count - len(selected):
            layer = sorted(layer, key=_by_accuracy)[: count - len(selected)]
        selected.extend(item[0] for item in layer)
        depth += 1
    return selected


def pareto_top(items: Sequence[tuple[str, float, float]], count: int) -> list[str]:
    """Choose ``count`` of ``items`` (hash, LUTs, accuracy) by accuracy per cost.

    Successive Pareto layers of accuracy (maximized) against LUTs (minimized) are taken while
    they fit completely. The layer that does not fit is thinned evenly along its LUT order,
    keeping its cheapest and its most accurate member.
    """
    remaining = sorted(items, key=lambda item: (item[1], -item[2], item[0]))
    selected: list[str] = []
    while remaining and len(selected) < count:
        layer, rest = [], []
        best = -math.inf
        for item in remaining:
            if item[2] > best:
                layer.append(item)
                best = item[2]
            else:
                rest.append(item)
        room = count - len(selected)
        if len(layer) > room:
            if room == 1:
                layer = [layer[-1]]
            else:
                step = (len(layer) - 1) / (room - 1)
                layer = [layer[round(i * step)] for i in range(room)]
        selected.extend(item[0] for item in layer)
        remaining = rest
    return selected


def _usable(row: dict[str, Any] | None) -> bool:
    """Tell whether a training row finished without error and has an accuracy."""
    if row is None or row.get("train", {}).get("error") is not None:
        return False
    accuracy = row["train"].get("best_val_acc")
    return isinstance(accuracy, (int, float)) and math.isfinite(accuracy)


def select_stage2(
    candidates: Sequence[Candidate], stage1: dict[str, dict[str, Any]], config: FrontTrainingConfig
) -> dict[str, list[str]]:
    """Stage-2 selection: hash -> the arms whose best ``config.top`` it is among.

    Every arm (the baseline included) selects among its own candidates with a usable stage-1
    result by :func:`stratified_top`; a candidate chosen by several arms is trained once.
    """
    selected: dict[str, list[str]] = {}
    for arm in arm_names(candidates):
        items = [
            (c.hash, c.lut, float(stage1[c.hash]["train"]["best_val_acc"]))
            for c in candidates
            if arm in c.arms and _usable(stage1.get(c.hash))
        ]
        for ghash in stratified_top(items, config.top, config.lut_bins):
            selected.setdefault(ghash, []).append(arm)
    return selected


def select_stage3(
    candidates: Sequence[Candidate], stage2: dict[str, dict[str, Any]], config: FrontTrainingConfig
) -> dict[str, list[str]]:
    """Stage-3 selection over the union of all arms: hash -> the arms it belongs to.

    The seed architectures (:data:`REFERENCE_ARM`) with a usable stage-2 result are added to
    the ``config.final`` Pareto members.
    """
    by_hash = {c.hash: c for c in candidates}
    items = [
        (ghash, by_hash[ghash].lut, float(row["train"]["best_val_acc"]))
        for ghash, row in stage2.items()
        if ghash in by_hash and _usable(row)
    ]
    chosen = pareto_top(items, config.final)
    chosen += [h for h, _, _ in items if REFERENCE_ARM in by_hash[h].arms and h not in chosen]
    return {ghash: list(by_hash[ghash].arms) for ghash in chosen}


# --- training ------------------------------------------------------------------------------


def train_candidate(
    genotype: dict[str, Any],
    dataset: ImageDataset | None,
    train_config: TrainConfig,
    device: torch.device | str | None,
    eval_test: bool = False,
) -> TrainResult:
    """Build the network of ``genotype`` and train it from scratch (as the ground truth does).

    The module is constructed under ``train_config.seed``; failures to build it are reported
    in the result like failures of the training itself.
    """
    import torch

    from finn.nas.space.build import to_module

    try:
        torch.manual_seed(train_config.seed)
        model = to_module(genotype)
    except Exception as exc:
        return TrainResult(error=f"build failed: {type(exc).__name__}: {exc}"[:500])
    if dataset is None:
        return TrainResult(error="no dataset")
    return train(model, dataset, train_config, device=device, eval_test=eval_test)


def latest_rows(path: Path) -> dict[str, dict[str, Any]]:
    """Training rows of a stage file by hash; a later row of a hash replaces an earlier one.

    A line that does not parse (a run killed while writing it) is skipped: that candidate
    simply has no result yet.
    """
    rows: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return rows
    with path.open() as f:
        for line in f:
            try:
                row = json.loads(line) if line.strip() else None
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and "hash" in row and isinstance(row.get("train"), dict):
                rows[row["hash"]] = row
    return rows


def append_row(path: Path, row: dict[str, Any]) -> None:
    """Append a training row; a torn last line of an earlier run is closed first."""
    torn = False
    if path.exists() and path.stat().st_size:
        with path.open("rb") as f:
            f.seek(-1, 2)
            torn = f.read(1) != b"\n"
    with path.open("a") as f:
        f.write(("\n" if torn else "") + json.dumps(row) + "\n")


def training_row(
    candidate: Candidate,
    result: dict[str, Any],
    stage: int,
    epochs: int,
    selected_for: Sequence[str],
    seconds: float,
    device: Any,
    reused: str | None,
) -> dict[str, Any]:
    """One row of a stage's ``training.jsonl``: the ground-truth row plus the stage fields."""
    record = candidate.record
    return {
        "hash": record.hash,
        "genotype": record.genotype,
        "params": record.params,
        "nodes": record.nodes,
        "proxies": (record.proxies or {}).get("scores", {}),
        "estimates": record.result.resources_total,
        "est_fps": record.result.est_fps,
        "train": result,
        "stage": stage,
        "epochs": epochs,
        "arms": list(candidate.arms),
        "selected_for": list(selected_for),
        "gpu_seconds": seconds,
        "device": str(device),
        "reused": reused,
        "cost_model": record.result.cost_model,
        "estimates_by_model": {
            name: estimate["total"]
            for name, estimate in record.result.estimates.items()
            if isinstance(estimate, dict) and estimate.get("total")
        },
    }


def summarize_stage(
    rows: Sequence[dict[str, Any]], stage: int, epochs: int, arms: Sequence[str]
) -> dict[str, Any]:
    """Summary of a stage: the proxy correlations of a ground-truth run plus per-arm totals."""
    usable = [row for row in rows if row["train"].get("error") is None]
    summary: dict[str, Any] = rank_correlations(usable) if usable else {"count": 0}
    summary["trained"] = len(rows)
    summary["usable"] = len(usable)
    summary["stage"] = stage
    summary["epochs"] = epochs
    summary["reused"] = sum(row.get("reused") is not None for row in rows)
    summary["gpu_seconds"] = sum(float(row.get("gpu_seconds") or 0.0) for row in rows)
    per_arm = {}
    for arm in arms:
        members = [row for row in rows if arm in row.get("arms", ())]
        accuracies = sorted(float(row["train"]["best_val_acc"]) for row in members if _usable(row))
        per_arm[arm] = {
            "trained": len(members),
            "usable": len(accuracies),
            "gpu_seconds": sum(float(row.get("gpu_seconds") or 0.0) for row in members),
            "best_val_acc": accuracies[-1] if accuracies else None,
            "median_val_acc": accuracies[len(accuracies) // 2] if accuracies else None,
        }
    summary["arms"] = per_arm
    return summary


def _run_stage(
    stage: int,
    selection: Sequence[tuple[Candidate, Sequence[str]]],
    out_dir: Path,
    config: FrontTrainingConfig,
    dataset: ImageDataset | None,
    device: Any,
    train_fn: Callable[..., TrainResult],
    say: Callable[[str], None],
    dry_run: bool,
    run_dirs: Sequence[str],
) -> tuple[dict[str, dict[str, Any]], int, int]:
    """Train the selected candidates of one stage.

    Returns the rows of the stage by hash, the number of candidates still without a result
    and how many of those have a reusable in-loop training (both 0 after a real run).
    Candidates with a row in the stage file are skipped (resume), unless that row carries an
    error and ``config.retry_failed`` is set. A dry run trains nothing and only counts.
    """
    recipe = config.recipe(stage)
    stage_dir = out_dir / STAGE_DIRS[stage]
    path = stage_dir / TRAINING_FILE
    rows = latest_rows(path)
    todo = []
    for candidate, selected_for in selection:
        row = rows.get(candidate.hash)
        if row is None or (config.retry_failed and row["train"].get("error") is not None):
            todo.append((candidate, selected_for))
    reusable = [c for c, _ in todo if stage == 1 and c.inloop is not None]
    say(
        f"stage {stage} ({recipe.epochs} epochs): {len(selection)} candidates, "
        f"{len(selection) - len(todo)} done, {len(reusable)} taken from in-loop training, "
        f"{len(todo) - len(reusable)} to train"
    )
    if dry_run:
        return rows, len(todo), len(reusable)
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / CONFIG_FILE).write_text(
        json.dumps(
            {
                "records": list(run_dirs),
                "stage": stage,
                "config": GroundTruthConfig(
                    count=len(selection),
                    selection="front_training",
                    seed=config.seed,
                    train=recipe,
                    require_proxies=False,
                ).to_dict(),
            },
            indent=2,
        )
    )
    t_start = time.perf_counter()
    trained = 0
    for candidate, selected_for in todo:
        if stage == 1 and candidate.inloop is not None:
            row = training_row(
                candidate,
                candidate.inloop,
                stage,
                candidate.inloop_epochs,
                selected_for,
                0.0,
                device,
                candidate.inloop_arm,
            )
        else:
            t_candidate = time.perf_counter()
            try:
                result = train_fn(candidate.record.genotype, dataset, recipe, device, stage == 3)
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception as exc:  # one bad candidate must not end the stage
                result = TrainResult(error=f"{type(exc).__name__}: {exc}"[:500])
            seconds = time.perf_counter() - t_candidate
            row = training_row(
                candidate,
                result.to_dict(),
                stage,
                recipe.epochs,
                selected_for,
                seconds,
                device,
                None,
            )
            trained += 1
            say(
                f"stage {stage}: {trained}/{len(todo) - len(reusable)} trained, best val acc "
                f"{result.best_val_acc:.3f} ({result.epochs_run} epochs, {seconds:.0f} s, "
                f"error={result.error}), "
                f"{(time.perf_counter() - t_start) / trained:.0f} s per candidate"
            )
        append_row(path, row)
        rows[candidate.hash] = row
    members = {c.hash: c for c, _ in selection}
    arms = arm_names(list(members.values()))
    summary = summarize_stage(list(rows.values()), stage, recipe.epochs, arms)
    (stage_dir / SUMMARY_FILE).write_text(json.dumps(summary, indent=2))
    return rows, 0, 0


def run_front_training(
    run_dirs: Sequence[str | Path | tuple[str | None, str | Path]],
    out_dir: str | Path,
    config: FrontTrainingConfig,
    dataset: ImageDataset | None = None,
    device: torch.device | str | None = "cpu",
    progress: Callable[[str], None] | None = None,
    train_fn: Callable[..., TrainResult] | None = None,
    default_recipe: TrainConfig | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Train the fronts of ``run_dirs`` by successive halving and return the summary.

    ``run_dirs`` are search and sampling run directories, optionally as ``NAME=DIR`` or
    ``(name, dir)`` to name the arm. ``train_fn(genotype, dataset, train_config, device,
    eval_test)`` trains one candidate (:func:`train_candidate` by default; the test split is
    only evaluated in stage 3). ``default_recipe`` is the recipe assumed for in-loop
    trainings of runs that did not record theirs (the task's training defaults). Resumable:
    re-running in the same ``out_dir`` trains only what is missing; a later stage is
    selected from the stored results of the stage before, so the selection of a resumed run
    is the one of an uninterrupted run. ``dry_run`` only selects and counts.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    say = progress or (lambda _msg: None)
    train_fn = train_fn or train_candidate
    runs = [load_run(directory, name) for name, directory in map(parse_run, run_dirs)]
    candidates = collect_candidates(runs, config, default_recipe)
    arms = arm_names(candidates)
    say(
        f"{len(candidates)} candidates: "
        + ", ".join(f"{arm} {sum(arm in c.arms for c in candidates)}" for arm in arms)
    )
    budget: dict[str, float] = {}
    for run in runs:
        for resource, value in run.resource_budget.items():
            budget[resource] = max(budget.get(resource, 0.0), float(value))
    directories = [str(run.directory) for run in runs]
    (out_dir / CONFIG_FILE).write_text(
        json.dumps(
            {
                "front_training": config.to_dict(),
                "task": config.task,
                "device": str(device),
                "resource_budget": budget or None,
                "runs": [
                    {
                        "name": run.name,
                        "kind": run.kind,
                        "directory": str(run.directory),
                        "front": len(run.front),
                        "quality": (run.config.get("search") or {}).get("quality"),
                    }
                    for run in runs
                ],
            },
            indent=2,
        )
    )
    t_start = time.perf_counter()
    stage_rows: dict[int, dict[str, dict[str, Any]]] = {}
    selections: dict[int, dict[str, list[str]]] = {1: {c.hash: list(c.arms) for c in candidates}}
    open_counts: dict[int, tuple[int, int]] = {}
    unselected: dict[int, int] = {}
    for stage in (1, 2, 3):
        if config.epochs_of(stage) <= 0:
            break
        if stage > 1 and open_counts[stage - 1][0] > 0:
            # Only in a dry run: the selection needs the results of the stage before.
            per_arm = sum(min(config.top, sum(arm in c.arms for c in candidates)) for arm in arms)
            unselected[2] = min(len(candidates), per_arm)
            if config.epochs_of(3) > 0:
                unselected[3] = min(config.final, unselected[2])
            break
        if stage == 2:
            selections[2] = select_stage2(candidates, stage_rows[1], config)
        elif stage == 3:
            selections[3] = select_stage3(candidates, stage_rows[2], config)
        chosen = [(c, selections[stage][c.hash]) for c in candidates if c.hash in selections[stage]]
        stage_rows[stage], *counts = _run_stage(
            stage, chosen, out_dir, config, dataset, device, train_fn, say, dry_run, directories
        )
        open_counts[stage] = (counts[0], counts[1])
    with (out_dir / CANDIDATES_FILE).open("w") as f:
        for candidate in candidates:
            row = {
                "hash": candidate.hash,
                "arms": candidate.arms,
                "lut": candidate.lut,
                "params": candidate.record.params,
                "inloop_arm": candidate.inloop_arm,
                "selected": {
                    str(stage): chosen[candidate.hash]
                    for stage, chosen in selections.items()
                    if candidate.hash in chosen
                },
            }
            f.write(json.dumps(row) + "\n")
    summary: dict[str, Any] = {
        "candidates": len(candidates),
        "arms": {arm: sum(arm in c.arms for c in candidates) for arm in arms},
        "dry_run": dry_run,
        "seconds": time.perf_counter() - t_start,
        "stages": {},
    }
    for stage, rows in stage_rows.items():
        selected = selections[stage]
        members = [rows[h] for h in selected if h in rows]
        summary["stages"][str(stage)] = {
            "epochs": config.epochs_of(stage),
            "selected": len(selected),
            "selected_per_arm": {
                arm: sum(arm in chosen for chosen in selected.values()) for arm in arms
            },
            "done": len(members),
            "usable": sum(_usable(row) for row in members),
            "reused": sum(row.get("reused") is not None for row in members),
            "to_train": open_counts[stage][0] - open_counts[stage][1],
            "to_reuse": open_counts[stage][1],
            "gpu_seconds": sum(float(row.get("gpu_seconds") or 0.0) for row in members),
        }
    for stage, count in unselected.items():
        summary["stages"][str(stage)] = {
            "epochs": config.epochs_of(stage),
            "selected_at_most": count,
        }
    (out_dir / SUMMARY_FILE).write_text(json.dumps(summary, indent=2))
    return summary
