"""Synthetic search, sampling and training directories for the tests of the post-search tools.

The records follow the documented formats (``CandidateEvaluation.to_dict`` lines, the
``config.json`` and ``summary.json`` of a search run, the training rows of ``finn nas
groundtruth`` and ``finn nas train-fronts``) with hand-picked numbers, so the tests can state
their expectations from first principles. Nothing here runs the oracle or a training.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from finn.nas.evaluate import CandidateEvaluation
from finn.nas.experiments.sampling import read_records
from finn.nas.result import EvalResult
from finn.nas.search import SearchConfig
from finn.nas.space import genotype_hash
from finn.nas.train import TrainConfig, TrainResult

#: Result keys that only exist in records written after the cost models and in-loop training.
NEW_RESULT_KEYS = ("estimates", "cost_model", "node_features", "throughput_sweep")


def evaluation(
    i: int,
    lut: float,
    score: float,
    trial: int,
    feasible: bool = True,
    training: dict[str, Any] | None = None,
    genotype: dict[str, Any] | None = None,
) -> CandidateEvaluation:
    """A search record of candidate ``i`` (hash ``h<i>``) proposed as trial ``trial``."""
    genotype = genotype or {"id": i}
    result = EvalResult(
        feasible=feasible,
        resources_total={"LUT": lut, "BRAM_18K": 1.0, "URAM": 0.0, "DSP": 0.0} if feasible else {},
        max_cycles=100,
        est_fps=1000.0,
        estimates={"analytical": {"total": {"LUT": lut}}, "emp": {"total": {"LUT": 2 * lut}}},
    )
    return CandidateEvaluation(
        genotype=genotype,
        hash=genotype_hash(genotype) if "id" not in genotype else f"h{i:03d}",
        result=result,
        proxies={"scores": {"nwot": score, "synflow": score}, "errors": {}},
        training=training,
        params=100 * (i + 1),
        nodes=3,
        seconds=2.0,
        meta={
            "trial": trial,
            "generation": trial // 4,
            "violation": 0.0 if feasible else 1.0,
            "values": [score, lut, 1.0, 100.0] if feasible else [-1e9, 1e9, 1e9, 1e9],
            "feasible": feasible,
        },
    )


def write_run(
    directory: Path,
    records: list[CandidateEvaluation],
    config: dict[str, Any] | None = None,
    summary: bool = True,
    old_schema: bool = False,
    file_name: str = "records.jsonl",
) -> Path:
    """Write a search (or sampling) directory; ``old_schema`` drops the newer record fields."""
    directory.mkdir(parents=True, exist_ok=True)
    search_config = SearchConfig(population_size=4, **(config or {}))
    with (directory / file_name).open("w") as f:
        for record in records:
            row = record.to_dict()
            if old_schema:
                row.pop("training")
                for key in NEW_RESULT_KEYS:
                    row["result"].pop(key)
            f.write(json.dumps(row) + "\n")
    (directory / "config.json").write_text(
        json.dumps({"space": {"task": "cifar10"}, "search": search_config.to_dict()})
    )
    if summary and file_name == "records.jsonl":
        from finn.nas.experiments.search import summarize_search

        (directory / "summary.json").write_text(
            json.dumps(summarize_search(search_config, read_records(directory / file_name)))
        )
    return directory


def strip_new_fields(records_file: Path) -> None:
    """Rewrite a records file as an older version wrote it (without the newer fields)."""
    rows = [json.loads(line) for line in records_file.read_text().splitlines() if line.strip()]
    with records_file.open("w") as f:
        for row in rows:
            row.pop("training", None)
            for key in NEW_RESULT_KEYS:
                row["result"].pop(key, None)
            f.write(json.dumps(row) + "\n")


def front_records(
    offset: int, count: int, shared: tuple[int, ...] = ()
) -> list[CandidateEvaluation]:
    """``count`` mutually non-dominated candidates (more LUTs, better score) plus shared ones.

    Candidate ``offset + k`` has ``100 * 2**k`` LUTs. One dominated and one infeasible
    candidate follow; they are never on the front.
    """
    records = []
    ids = [*shared, *range(offset, offset + count - len(shared))]
    for trial, i in enumerate(ids):
        k = i % 100
        records.append(evaluation(i, 100.0 * 2**k, 10.0 + k, trial))
    records.append(evaluation(offset + 90, 1e6, 1.0, len(ids)))  # dominated
    records.append(evaluation(offset + 91, 0.0, 0.0, len(ids) + 1, feasible=False))
    return records


def stub_training(calls: list[tuple[str, int, bool]], fail: str | None = None) -> Any:
    """A training function: accuracy grows with the candidate id and the epochs; no torch."""

    def train_fn(
        genotype: dict[str, Any],
        dataset: Any,
        config: TrainConfig,
        device: Any,
        eval_test: bool = False,
    ) -> TrainResult:
        name = f"h{genotype['id']:03d}"
        calls.append((name, config.epochs, eval_test))
        if name == fail:
            raise RuntimeError("CUDA out of memory")
        accuracy = min(0.99, 0.1 + 0.01 * (genotype["id"] % 100) + 0.001 * config.epochs)
        return TrainResult(
            val_acc=[accuracy] * config.epochs,
            final_val_acc=accuracy,
            best_val_acc=accuracy,
            test_acc=accuracy if eval_test else None,
            epochs_run=config.epochs,
            seconds=1.0,
        )

    return train_fn


def training_row(
    name: str,
    lut: float,
    accuracy: float | None,
    arms: list[str] | None = None,
    stage: int = 1,
    epochs: int = 3,
    seconds: float = 360.0,
    reused: str | None = None,
    error: str | None = None,
    proxies: dict[str, float] | None = None,
    estimates_by_model: dict[str, dict[str, float]] | None = None,
    fps: float = 1000.0,
) -> dict[str, Any]:
    """One training row (``accuracy`` as a fraction; ``None`` with an ``error``)."""
    value = float("nan") if accuracy is None else accuracy
    row: dict[str, Any] = {
        "hash": name,
        "genotype": {"id": name},
        "params": int(lut),
        "nodes": 3,
        "proxies": proxies or {},
        "estimates": {"LUT": lut, "BRAM_18K": 1.0, "URAM": 0.0, "DSP": 0.0},
        "est_fps": fps,
        "train": {
            "val_acc": [] if accuracy is None else [value] * epochs,
            "train_loss": [1.0] * epochs,
            "final_val_acc": value,
            "best_val_acc": value,
            "test_acc": None,
            "epochs_run": 0 if accuracy is None else epochs,
            "seconds": seconds,
            "diverged": False,
            "error": error,
        },
    }
    if arms is not None:
        row.update(
            {
                "stage": stage,
                "epochs": epochs,
                "arms": arms,
                "selected_for": arms,
                "gpu_seconds": 0.0 if reused else seconds,
                "device": "cpu",
                "reused": reused,
                "cost_model": "analytical",
                "estimates_by_model": estimates_by_model or {},
            }
        )
    return row


def write_training_dir(
    directory: Path, rows: list[dict[str, Any]], epochs: int | None = None, records: str = "x"
) -> Path:
    """Write a ``finn nas groundtruth``-style directory (no summary: the readers compute it)."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "training.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    config: dict[str, Any] = {"records": records, "config": {}}
    if epochs is not None:
        config["config"] = {"train": {"epochs": epochs}}
    (directory / "config.json").write_text(json.dumps(config))
    return directory


def write_front_training(
    directory: Path,
    stages: dict[int, list[dict[str, Any]]],
    protocol: dict[str, Any] | None = None,
    resource_budget: dict[str, float] | None = None,
    runs: list[dict[str, Any]] | None = None,
) -> Path:
    """Write a ``finn nas train-fronts`` output from training rows per stage."""
    directory.mkdir(parents=True, exist_ok=True)
    protocol = {"epochs_all": 3, "epochs_top": 30, "epochs_final": 0, **(protocol or {})}
    epochs = {1: protocol["epochs_all"], 2: protocol["epochs_top"], 3: protocol["epochs_final"]}
    membership: dict[str, list[str]] = {}
    for stage, rows in stages.items():
        write_training_dir(directory / f"stage{stage}", rows, epochs[stage])
        for row in rows:
            membership.setdefault(row["hash"], row.get("arms") or [])
    (directory / "config.json").write_text(
        json.dumps(
            {
                "front_training": protocol,
                "task": "cifar10",
                "resource_budget": resource_budget,
                "runs": runs or [],
            }
        )
    )
    with (directory / "candidates.jsonl").open("w") as f:
        for name, arms in membership.items():
            f.write(json.dumps({"hash": name, "arms": arms}) + "\n")
    return directory
