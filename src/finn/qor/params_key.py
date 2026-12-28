"""Canonical identity of a microbenchmark run: its parameter set.

The result database is deduplicated on all ``params.*`` values and the random sampler skips
configurations that already exist, so both must agree on how a parameter set is turned into
a key. This module is the shared definition. It also offers a stdlib-only reader of the
database JSON files for the sampler, which runs on the cluster without pandas.
"""

import json
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

#: Run parameters that never influence the implementation (infrastructure switches).
IRRELEVANT_PARAMS: tuple[str, ...] = (
    "generate_outputs",
    "store_results_in_dvc_experiment",
    "store_results_in_dvc_data",
    # legacy key of old microbenchmark configs that never had an effect
    "dut_duplication",
    # time limit per tool call of a microbenchmark build (finn.benchmarking.dut.microbench_base)
    "tool_timeout_s",
)


def irrelevant_param_cols() -> list[str]:
    """:data:`IRRELEVANT_PARAMS` as flattened database column names."""
    return [f"params.{name}" for name in IRRELEVANT_PARAMS]


def make_hashable(obj: Any) -> Any:
    """Recursively convert lists/dicts to tuples so the result is hashable."""
    if isinstance(obj, (list, tuple)):
        return tuple(make_hashable(e) for e in obj)
    if isinstance(obj, dict):
        return tuple(sorted((k, make_hashable(v)) for k, v in obj.items()))
    return obj


def params_key(
    params: dict, keys: Iterable[str] | None = None, ignore: Iterable[str] = IRRELEVANT_PARAMS
) -> tuple:
    """Hashable key of a parameter set: sorted ``(name, value)`` pairs over ``keys``
    (default: all keys of ``params``) minus ``ignore``. Missing keys count as ``None``."""
    ignore = set(ignore)
    names = sorted(set(keys) if keys is not None else set(params))
    return tuple((name, make_hashable(params.get(name))) for name in names if name not in ignore)


def iter_database_runs(database_path: str, operator: str) -> Iterator[tuple[dict, dict]]:
    """Yield ``(file metadata, run)`` for every run of an operator in the database
    (``<database>/<operator>/*.json``); nothing if the operator folder does not exist."""
    operator_dir = Path(database_path) / operator
    if not operator_dir.is_dir():
        return
    for path in sorted(operator_dir.iterdir()):
        if path.suffix != ".json":
            continue
        with path.open() as f:
            entry = json.load(f)
        metadata = {k: v for k, v in entry.items() if k != "runs"}
        for run in entry.get("runs", []):
            yield metadata, run


def run_status(run: dict) -> str | None:
    """Status (``ok``/``skipped``/``failed``) recorded for a database run."""
    return (run.get("metrics") or {}).get("status")


def existing_param_keys(
    database_path: str,
    operator: str,
    keys: Iterable[str],
    statuses: Iterable[str] | None = ("ok",),
    ignore: Iterable[str] = IRRELEVANT_PARAMS,
    keep: Callable[[list[tuple[dict, dict]]], list[bool]] | None = None,
) -> tuple[set[tuple], dict]:
    """Keys (see :func:`params_key`, projected onto ``keys``) of all database runs of an
    operator whose status is in ``statuses`` (None = any status). ``keep`` maps the
    ``(file metadata, run)`` pairs to a mask of the runs that count (e.g. the operator spec's
    ``drop_broken_runs``, so that obsolete runs do not block resampling their configuration).
    Returns the set and a stats dict (files, runs, keys, dropped)."""
    keys = list(keys)
    statuses = None if statuses is None else set(statuses)
    files: set[str] = set()
    n_runs = 0
    entries: list[tuple[dict, dict]] = []
    for metadata, run in iter_database_runs(database_path, operator):
        n_runs += 1
        files.add(str(metadata.get("pipeline_id")))
        if statuses is not None and run_status(run) not in statuses:
            continue
        entries.append((metadata, run))
    n_dropped = 0
    if keep is not None and entries:
        mask = keep(entries)
        n_dropped = len(entries) - sum(bool(m) for m in mask)
        entries = [e for e, m in zip(entries, mask, strict=True) if m]
    found = {params_key(run.get("params", {}), keys, ignore) for _, run in entries}
    return found, {"files": len(files), "runs": n_runs, "keys": len(found), "dropped": n_dropped}
