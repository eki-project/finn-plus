"""Frozen copies of QoR model sets (``finn nas snapshot-models``).

The model store on the cluster is overwritten by every fit, so a result that only names a
store directory cannot be attributed to the models that produced it. A snapshot copies the
model files of the sets in use into a directory of the experiment and records a content hash
per set; all jobs of one pipeline then load the snapshot (``--qor-model-dir
NAME=<snapshot>/NAME``) and refer to its hash.

Only the model files are copied (pickles and their JSON sidecars, see
``finn.nas.cost.model_files``); nothing is unpickled, so no model dependency is needed.
"""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from finn.nas.cost import SNAPSHOT_FILE, combine_hashes, file_hash, model_files, set_provenance

SCHEMA_VERSION = 1


def _files_of(directory: Path) -> dict[str, dict[str, Any]]:
    """Hash and size of every model file of ``directory``, by file name."""
    return {
        path.name: {"sha256": file_hash(path), "bytes": path.stat().st_size}
        for path in model_files(directory)
    }


def _set_hash(files: dict[str, dict[str, Any]]) -> str:
    """Content hash of a set from its file table (equals ``finn.nas.cost.content_hash``)."""
    return combine_hashes({name: entry["sha256"] for name, entry in files.items()})


def read_snapshot(out_dir: str | Path) -> dict[str, Any] | None:
    """Read the description of the snapshot in ``out_dir``, ``None`` if there is none."""
    path = Path(out_dir) / SNAPSHOT_FILE
    return json.loads(path.read_text()) if path.is_file() else None


def verify_snapshot(out_dir: str | Path) -> dict[str, Any]:
    """Check the files of the snapshot in ``out_dir`` against its recorded hashes.

    Returns the snapshot description; raises ``ValueError`` if there is no snapshot or a file
    is missing, changed or was added.
    """
    out_dir = Path(out_dir)
    snapshot = read_snapshot(out_dir)
    if snapshot is None:
        raise ValueError(f"{out_dir} holds no model snapshot ({SNAPSHOT_FILE} is missing)")
    for name, entry in snapshot["sets"].items():
        found = {file: info["sha256"] for file, info in _files_of(out_dir / name).items()}
        recorded = {file: info["sha256"] for file, info in entry["files"].items()}
        if found != recorded:
            changed = sorted(
                file for file in set(found) | set(recorded) if found.get(file) != recorded.get(file)
            )
            raise ValueError(
                f"model snapshot {out_dir}: set {name!r} does not match its recorded hash "
                f"(files: {', '.join(changed)})"
            )
    return snapshot


def snapshot_models(out_dir: str | Path, sets: dict[str, str]) -> dict[str, Any]:
    """Copy the model sets ``name -> directory`` into ``out_dir/<name>/`` and describe them.

    ``out_dir/snapshot.json`` records, per set, the source directory, the content hash, the
    files (hash and size) and the provenance of every model (regressor, fit date, samples,
    score), plus one hash over all sets. Running it again on an existing snapshot copies
    nothing: the files are verified against the recorded hashes and the description is
    returned with ``verified`` set, and ``source_changed`` names the sets whose source
    directory holds different models by now (the store was refitted). A snapshot is only
    reused for the same set names; anything else raises ``ValueError``.
    """
    out_dir = Path(out_dir)
    if not sets:
        raise ValueError("no model sets given")
    for name, source in sets.items():
        if not name or Path(name).name != name or name == SNAPSHOT_FILE:
            raise ValueError(f"{name!r} is not a usable model set name")
        if not model_files(source):
            raise ValueError(f"no QoR models found in {source} (set {name!r})")

    if read_snapshot(out_dir) is not None:
        snapshot = verify_snapshot(out_dir)
        if set(snapshot["sets"]) != set(sets):
            raise ValueError(
                f"{out_dir} already holds a snapshot of other model sets "
                f"({', '.join(snapshot['sets'])}); use a new directory"
            )
        snapshot["verified"] = True
        snapshot["source_changed"] = sorted(
            name
            for name, source in sets.items()
            if _set_hash(_files_of(Path(source))) != snapshot["sets"][name]["hash"]
        )
        return snapshot

    out_dir.mkdir(parents=True, exist_ok=True)
    described: dict[str, dict[str, Any]] = {}
    for name, source in sets.items():
        target = out_dir / name
        if target.exists():  # left over from an interrupted snapshot
            shutil.rmtree(target)
        target.mkdir()
        for path in model_files(source):
            shutil.copyfile(path, target / path.name)
        # hash what was copied: the store may be overwritten while the snapshot is taken
        files = _files_of(target)
        described[name] = {
            "source": str(Path(source).absolute()),
            "hash": _set_hash(files),
            "models": len(files) // 2,
            "files": files,
            "provenance": set_provenance(name, str(target.absolute())),
        }
    snapshot = {
        "schema": SCHEMA_VERSION,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "hash": combine_hashes({name: entry["hash"] for name, entry in described.items()}),
        "sets": described,
    }
    # written last and atomically: a directory without it is an incomplete snapshot
    temporary = out_dir / (SNAPSHOT_FILE + ".tmp")
    temporary.write_text(json.dumps(snapshot, indent=2))
    temporary.replace(out_dir / SNAPSHOT_FILE)
    snapshot["verified"] = False
    snapshot["source_changed"] = []
    return snapshot
