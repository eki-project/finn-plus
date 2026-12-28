"""Task functions for the worker pool tests: they run in spawned worker processes.

Module-level and picklable by reference, so a worker imports this module to run them. The
ones that never return ignore ``SIGALRM``, like a candidate that hangs inside native code
where the alarm of the evaluator cannot interrupt it.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def echo(value: Any) -> Any:
    """Return the argument."""
    return value


def worker_pid(_index: int = 0) -> int:
    """Return the process id of the worker."""
    return os.getpid()


def sleep_then(value: Any, seconds: float) -> Any:
    """Return ``value`` after ``seconds``."""
    time.sleep(seconds)
    return value


def hang() -> None:
    """Never return, whatever alarm is pending."""
    if hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, signal.SIG_IGN)
    while True:
        time.sleep(3600)


def hang_with_child(pid_file: str) -> None:
    """Start a child process, write its process id to ``pid_file`` and never return."""
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3600)"])  # noqa: S603
    Path(pid_file).write_text(str(child.pid))
    hang()


def die(code: int = 1) -> None:
    """End the worker process at once, as a crash would."""
    os._exit(code)


def die_once(marker: str, value: Any) -> Any:
    """End the worker process on the first call (``marker`` does not exist yet), then return."""
    path = Path(marker)
    if not path.exists():
        path.write_text("died")
        os._exit(1)
    return value


def fail(message: str) -> None:
    """Raise an error."""
    raise ValueError(message)


def unpicklable() -> Any:
    """Return something that cannot be sent back."""
    return lambda: None


def failing_initializer() -> None:
    """A worker initializer that raises."""
    raise RuntimeError("no initialization today")


#: Behaviour of :func:`fake_worker_task` by ``seed % 10``.
OK, HANG, DIE, DIE_ONCE = 0, 1, 2, 3


def fake_worker_task(
    genotype: dict[str, Any], config_dict: dict[str, Any], work_dir: str, seed: int
) -> dict[str, Any]:
    """Stand-in for ``finn.nas.evaluate._worker_task``: the seed selects what happens.

    ``seed % 10``: 0 returns a feasible evaluation (``LUT`` = seed), 1 hangs, 2 ends the worker
    process, 3 ends it on the first attempt only.
    """
    from finn.nas.evaluate import CandidateEvaluation
    from finn.nas.result import EvalResult
    from finn.nas.space import genotype_hash

    assert "oracle" in config_dict
    behaviour = seed % 10
    if behaviour == HANG:
        hang()
    if behaviour == DIE:
        die()
    if behaviour == DIE_ONCE:
        die_once(str(Path(work_dir) / f"died_once_{seed}"), None)
    result = EvalResult(feasible=True, resources_total={"LUT": float(seed)})
    return CandidateEvaluation(
        genotype=genotype, hash=genotype_hash(genotype), result=result, seconds=0.01
    ).to_dict()
