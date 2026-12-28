"""Checkpoints of a run directory, so that a run can be continued by another job.

A run writes to a directory that may not outlive its job (a node-local disk); its files
(records, the Optuna journal, the configuration) are therefore copied to a checkpoint
directory on a persistent file system whenever they are consistent with each other, and a
later run with the same checkpoint directory starts from that copy.

Layout of a checkpoint directory::

    checkpoint.json      the pointer: which state is current, and what it holds
    state-000007/        the files of that state

A state is written to a temporary directory, renamed into place and only then made current by
replacing ``checkpoint.json`` atomically; the state before it is removed afterwards. A crash
at any point therefore leaves the pointer on a complete state, and a reader never sees files
of two different moments. The module depends on the standard library only.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable

CHECKPOINT_FILE = "checkpoint.json"
STATE_PREFIX = "state-"


class CheckpointMismatchError(ValueError):
    """The checkpoint directory holds the state of a different run."""


def count_records(path: Path) -> int:
    """Return the number of records (non-empty lines) of a JSON-lines file, 0 if missing."""
    if not path.exists():
        return 0
    with path.open("rb") as f:
        return sum(1 for line in f if line.strip())


def _fsync_directory(path: Path) -> None:
    """Flush the directory entry changes of ``path`` to disk where the platform allows it."""
    with contextlib.suppress(OSError):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _copy_synced(source: Path, target: Path) -> int:
    """Copy a file, flush the copy to disk and return its size in bytes."""
    with source.open("rb") as src, target.open("wb") as dst:
        shutil.copyfileobj(src, dst, length=1 << 20)
        dst.flush()
        os.fsync(dst.fileno())
        return dst.tell()


def read_checkpoint(checkpoint_dir: str | Path) -> dict[str, Any] | None:
    """Return the pointer of the current state, ``None`` without a usable checkpoint.

    The returned dictionary is the content of ``checkpoint.json`` plus ``path``, the directory
    that holds the files. A pointer whose files are missing or of another size than recorded
    (a checkpoint directory that was copied while it was written) is not usable.
    """
    checkpoint_dir = Path(checkpoint_dir)
    try:
        pointer = json.loads((checkpoint_dir / CHECKPOINT_FILE).read_text())
        state_dir = checkpoint_dir / pointer["current"]
        for name, size in pointer["files"].items():
            if (state_dir / name).stat().st_size != size:
                return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    pointer["path"] = state_dir
    return pointer


def save_checkpoint(
    checkpoint_dir: str | Path, files: Iterable[Path], state: dict[str, Any]
) -> dict[str, Any]:
    """Make the given files (those that exist) the current state of the checkpoint.

    ``state`` describes it (``records``: the number of records it holds, the kind of run and
    whatever identifies or summarizes it) and is stored in the pointer together with the
    file sizes and the time. The files must not change during the call. Returns the pointer.
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    serials = [0]
    for entry in checkpoint_dir.glob(f"{STATE_PREFIX}*"):
        with contextlib.suppress(ValueError):
            serials.append(int(entry.name[len(STATE_PREFIX) :]))
    name = f"{STATE_PREFIX}{max(serials) + 1:06d}"
    temporary = checkpoint_dir / f".{name}.tmp"
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir()
    sizes = {}
    for path in files:
        if path.exists():
            sizes[path.name] = _copy_synced(path, temporary / path.name)
    _fsync_directory(temporary)
    temporary.rename(checkpoint_dir / name)
    now = time.time()
    pointer = {
        **state,
        "current": name,
        "files": sizes,
        "time": now,
        "timestamp": datetime.fromtimestamp(now, UTC).isoformat(timespec="seconds"),
    }
    pointer_tmp = checkpoint_dir / f".{CHECKPOINT_FILE}.tmp"
    with pointer_tmp.open("w") as f:
        f.write(json.dumps(pointer, indent=2))
        f.flush()
        os.fsync(f.fileno())
    pointer_tmp.replace(checkpoint_dir / CHECKPOINT_FILE)
    _fsync_directory(checkpoint_dir)
    # Only now the earlier states (and what a crashed save left behind) can go.
    for entry in checkpoint_dir.iterdir():
        if entry.name != name and entry.name.lstrip(".").startswith(STATE_PREFIX):
            shutil.rmtree(entry, ignore_errors=True)
    return pointer


def restore_checkpoint(
    checkpoint_dir: str | Path,
    out_dir: str | Path,
    records_file: str | None = None,
    run: dict[str, Any] | None = None,
    when_level: bool = False,
) -> dict[str, Any] | None:
    """Copy the current state into ``out_dir`` if it is ahead of what ``out_dir`` holds.

    "Ahead" means more records than the records file of ``out_dir`` has (``records_file``,
    default: the one named in the pointer); an output directory that is ahead of the
    checkpoint is left alone, and one that is level with it unless ``when_level`` is set
    (for a run whose other files may be past the last consistent state, e.g. an Optuna journal
    with the trials of an interrupted generation). ``run`` identifies the run that wants to
    resume: a checkpoint that carries a different identity raises
    :class:`CheckpointMismatchError` instead of being mixed into this run. Returns the pointer
    if files were restored, else ``None``.
    """
    pointer = read_checkpoint(checkpoint_dir)
    if pointer is None:
        return None
    if run is not None and pointer.get("run") is not None:
        expected = json.loads(json.dumps(run))
        if pointer["run"] != expected:
            differing = sorted(
                key
                for key in set(expected) | set(pointer["run"])
                if expected.get(key) != pointer["run"].get(key)
            )
            raise CheckpointMismatchError(
                f"the checkpoint in {checkpoint_dir} belongs to a different run (it differs "
                f"in {', '.join(differing)}); use another checkpoint directory or remove it"
            )
    out_dir = Path(out_dir)
    records_file = records_file or pointer.get("records_file")
    if records_file is None or records_file not in pointer["files"]:
        return None
    held, local = int(pointer.get("records", 0)), count_records(out_dir / records_file)
    if held == 0 or held < local or (held == local and not when_level):
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    state_dir: Path = pointer["path"]
    for name in pointer["files"]:
        temporary = out_dir / f".{name}.restore"
        shutil.copyfile(state_dir / name, temporary)
        temporary.replace(out_dir / name)
    return pointer
