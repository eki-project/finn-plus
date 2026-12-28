"""A pool of worker processes whose tasks have a deadline that the parent enforces.

``concurrent.futures.ProcessPoolExecutor`` cannot bound the run time of a task: a worker that
hangs inside native code (where no Python signal handler runs) blocks its future forever, and
killing a worker breaks the whole executor. :class:`WorkerPool` therefore keeps one pipe per
worker and hands out the tasks itself, so it knows which task runs in which process and since
when. A task that exceeds its deadline has its worker killed (``SIGKILL`` to the worker's
process group) and is reported as timed out; a task whose worker dies on its own (out of
memory, segmentation fault) is retried once in a fresh worker and reported as died after the
second death. Neither affects the tasks of the other workers.

A dispatcher thread in the parent does this bookkeeping, so the workers stay busy and the
deadlines hold while the caller is occupied with something else between two results (the
search trains candidates there). The module depends on the standard library only.
"""

from __future__ import annotations

import atexit
import contextlib
import multiprocessing.util
import os
import pickle
import queue
import signal
import threading
import time
import traceback
import weakref
from collections import deque
from dataclasses import dataclass
from multiprocessing import connection, get_context
from typing import TYPE_CHECKING, Any, Self

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from multiprocessing.connection import Connection
    from multiprocessing.process import BaseProcess

#: Seconds an idle worker gets to exit after it was told to before it is killed.
EXIT_GRACE_S = 10.0
#: Worker starts in a row that may fail (death or no sign of life) before the pool gives up.
MAX_FAILED_STARTS = 3


class PoolError(RuntimeError):
    """The pool cannot run tasks: its workers do not start or its dispatcher failed."""


@dataclass
class TaskOutcome:
    """How one task of :meth:`WorkerPool.run` ended."""

    #: ``"ok"`` (``value`` is the return value), ``"error"`` (the task raised; ``message`` is
    #: the traceback), ``"timeout"`` (killed by the parent at the deadline) or ``"died"`` (its
    #: worker process died in every attempt).
    status: str
    value: Any = None
    message: str = ""
    #: Run time of the last attempt as the parent saw it.
    seconds: float = 0.0
    #: How many workers the task was started in.
    attempts: int = 1


def _worker_main(
    conn: Connection, initializer: Callable[..., None] | None, initargs: tuple[Any, ...]
) -> None:
    """Run tasks received over ``conn`` until told to stop or the parent is gone.

    Messages to the parent: ``("ready",)`` after the initializer, ``("init_error", text)`` if
    it raised, and ``("done", task id, succeeded, value or traceback)`` per task.
    """
    if hasattr(os, "setpgrp"):
        # Own process group: the parent kills the worker together with whatever it started.
        with contextlib.suppress(OSError):
            os.setpgrp()
    try:
        if initializer is not None:
            initializer(*initargs)
    except BaseException:  # reported to the parent, which gives up
        conn.send(("init_error", traceback.format_exc()))
        return
    conn.send(("ready",))
    while True:
        try:
            item = conn.recv()
        except (EOFError, OSError):
            return  # the parent is gone
        if item is None:
            return
        task_id, payload = item
        try:
            function, args = pickle.loads(payload)  # sent by the parent process
            message = ("done", task_id, True, function(*args))
        except Exception:  # the traceback is the result
            message = ("done", task_id, False, traceback.format_exc())
        try:
            conn.send(message)
        except (EOFError, BrokenPipeError):
            return
        except Exception:  # a result that cannot be pickled
            conn.send(("done", task_id, False, traceback.format_exc()))


@dataclass(eq=False)
class _Task:
    """One submitted task and its bookkeeping."""

    task_id: int
    batch: int
    key: Any
    function: Callable[..., Any]
    args: tuple[Any, ...]
    attempts: int = 0
    payload: bytes | None = None


@dataclass(eq=False)
class _Worker:
    """One worker process as the parent sees it."""

    process: BaseProcess
    conn: Connection
    spawned_at: float
    ready: bool = False
    task: _Task | None = None
    started_at: float = 0.0
    tasks_done: int = 0
    #: Set once the worker was told to exit; the time it has to be gone by.
    exit_by: float | None = None


def _kill(process: BaseProcess) -> None:
    """Kill a worker process and, where it leads one, its process group; then reap it."""
    pid = process.pid
    multiprocessing.util.debug(f"killing the worker process {pid}")
    if pid is not None and hasattr(os, "killpg"):
        with contextlib.suppress(OSError):
            if os.getpgid(pid) == pid:
                os.killpg(pid, signal.SIGKILL)
    with contextlib.suppress(OSError, ValueError, AttributeError):
        process.kill()
    with contextlib.suppress(OSError, ValueError, AssertionError):
        process.join(timeout=EXIT_GRACE_S)


#: Pools with live workers, closed at interpreter exit: a worker that never returns would
#: otherwise block multiprocessing's exit handler, which joins every child process. Exit
#: handlers run in reverse order of registration and ``multiprocessing.util`` registered its
#: own when it was imported above, so the one below runs first.
_LIVE_POOLS: weakref.WeakSet[WorkerPool] = weakref.WeakSet()


def _close_live_pools() -> None:
    """Close every pool that is still open (exit handler)."""
    for pool in list(_LIVE_POOLS):
        pool.close()


atexit.register(_close_live_pools)


class WorkerPool:
    """Worker processes that run one task at a time, with a parent-enforced deadline.

    ``deadline_s`` bounds the run time of one task attempt (``None``: unbounded) and
    ``startup_timeout_s`` the time a new worker has to report that it is initialized.
    Workers are started on demand (``spawn`` start method by default), replaced after
    ``max_tasks_per_worker`` tasks and whenever one was killed or died. One :meth:`run` may
    be active at a time.
    """

    def __init__(
        self,
        n_workers: int,
        initializer: Callable[..., None] | None = None,
        initargs: tuple[Any, ...] = (),
        max_tasks_per_worker: int | None = None,
        deadline_s: float | None = None,
        startup_timeout_s: float | None = 600.0,
        start_method: str = "spawn",
    ) -> None:
        """Create the pool; processes and the dispatcher thread start with the first task."""
        if n_workers < 1:
            raise ValueError("a worker pool needs at least one worker")
        self.n_workers = n_workers
        self.initializer = initializer
        self.initargs = initargs
        self.max_tasks_per_worker = max_tasks_per_worker
        self.deadline_s = deadline_s if deadline_s is not None and deadline_s > 0 else None
        self.startup_timeout_s = startup_timeout_s
        self._context = get_context(start_method)
        self._lock = threading.RLock()
        self._queue: deque[_Task] = deque()
        self._workers: list[_Worker] = []
        self._leaving: list[_Worker] = []
        self._results: queue.SimpleQueue[tuple[int, Any, TaskOutcome] | None] = queue.SimpleQueue()
        self._thread: threading.Thread | None = None
        self._wake_recv: Connection | None = None
        self._wake_send: Connection | None = None
        self._wake_pending = False
        self._closing = False
        self._closed = False
        self._fatal: BaseException | None = None
        self._batch = 0
        self._cancelled: set[int] = set()
        self._dropped: set[int] = set()
        self._next_task_id = 0
        self._max_running: int | None = None
        self._failed_starts = 0
        #: Every process id the pool ever started (for diagnostics and tests).
        self.pids: list[int] = []
        #: Tasks killed at their deadline and attempts that ended with the death of a worker.
        self.timeouts = 0
        self.deaths = 0

    def __enter__(self) -> Self:
        """Return the pool (workers start on demand)."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close the pool."""
        self.close()

    def run(
        self,
        tasks: Iterable[tuple[Any, Callable[..., Any], tuple[Any, ...]]],
        max_running: int | None = None,
    ) -> Iterator[tuple[Any, TaskOutcome]]:
        """Run ``(key, function, args)`` tasks; yield ``(key, outcome)`` as each one ends.

        ``function`` and ``args`` have to be picklable (``function`` by reference). At most
        ``max_running`` tasks (default: one per worker) run at a time. When the generator is
        closed before all outcomes were taken, the tasks that are left are cancelled and the
        workers running them are killed.
        """
        with self._lock:
            if self._closed or self._closing:
                raise PoolError("the worker pool is closed")
            if self._fatal is not None:
                raise PoolError(f"the worker pool failed: {self._fatal}") from self._fatal
            self._batch += 1
            batch = self._batch
            self._max_running = max_running
            remaining = 0
            for key, function, args in tasks:
                self._queue.append(_Task(self._next_task_id, batch, key, function, tuple(args)))
                self._next_task_id += 1
                remaining += 1
            self._start_dispatcher()
            self._wake()
        try:
            while remaining:
                item = self._next_result()
                if item[0] != batch:
                    continue  # left over from a cancelled batch
                remaining -= 1
                yield item[1], item[2]
        finally:
            if remaining:
                self._cancel(batch)

    def status(self) -> dict[str, Any]:
        """Return a snapshot: live workers, running and queued tasks, the longest runner."""
        now = time.monotonic()
        with self._lock:
            running = [(now - w.started_at, w.task.key) for w in self._workers if w.task]
            longest = max(running, key=lambda item: item[0], default=None)
            return {
                "workers": len(self._workers),
                "running": len(running),
                "queued": len(self._queue),
                "longest_running_s": longest[0] if longest else 0.0,
                "longest_running_key": longest[1] if longest else None,
                "timeouts": self.timeouts,
                "deaths": self.deaths,
            }

    def close(self) -> None:
        """Stop the dispatcher and all workers (idempotent); running tasks are killed."""
        with self._lock:
            if self._closed:
                return
            self._closing = True
            self._wake()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=EXIT_GRACE_S)
            if thread.is_alive():
                # It is reading the result of a worker that stopped sending: the death of
                # the worker ends the read.
                for worker in list(self._workers):
                    _kill(worker.process)
                thread.join()
        with self._lock:
            self._queue.clear()
            for worker in self._workers:
                if worker.task is None and worker.ready:
                    self._tell_to_exit(worker)
                else:
                    _kill(worker.process)
            exit_by = time.monotonic() + EXIT_GRACE_S
            for worker in self._workers + self._leaving:
                with contextlib.suppress(OSError, ValueError, AssertionError):
                    worker.process.join(timeout=max(0.0, exit_by - time.monotonic()))
                if worker.process.is_alive():
                    _kill(worker.process)
                self._release(worker)
            self._workers.clear()
            self._leaving.clear()
            for end in (self._wake_recv, self._wake_send):
                if end is not None:
                    end.close()
            self._wake_recv = self._wake_send = None
            self._closed = True
            self._results.put(None)
        _LIVE_POOLS.discard(self)

    # -- the calling thread -----------------------------------------------------------------

    def _next_result(self) -> tuple[int, Any, TaskOutcome]:
        """Wait for the next outcome; raise :class:`PoolError` if none can come anymore."""
        while True:
            try:
                item = self._results.get(timeout=1.0)
            except queue.Empty:
                thread = self._thread
                if self._fatal is None and thread is not None and thread.is_alive():
                    continue
                item = None
            if item is not None:
                return item
            if self._fatal is not None:
                raise PoolError(f"the worker pool failed: {self._fatal}") from self._fatal
            raise PoolError("the worker pool was closed while tasks were pending")

    def _cancel(self, batch: int) -> None:
        """Drop the queued tasks of ``batch``; the dispatcher kills the workers that run one."""
        with self._lock:
            self._queue = deque(task for task in self._queue if task.batch != batch)
            self._cancelled.add(batch)
            self._wake()

    def _start_dispatcher(self) -> None:
        """Start the dispatcher thread and its wake-up pipe on first use."""
        if self._thread is not None:
            return
        self._wake_recv, self._wake_send = self._context.Pipe(duplex=False)
        self._thread = threading.Thread(target=self._loop, name="nas-worker-pool", daemon=True)
        self._thread.start()
        _LIVE_POOLS.add(self)

    def _wake(self) -> None:
        """Make the dispatcher look at the queue (at most one wake-up is pending)."""
        if self._wake_send is not None and not self._wake_pending:
            self._wake_pending = True
            with contextlib.suppress(OSError, ValueError):
                self._wake_send.send_bytes(b"w")

    # -- the dispatcher thread --------------------------------------------------------------

    def _loop(self) -> None:
        """Hand out tasks, collect results and enforce the deadlines until the pool closes."""
        try:
            while True:
                with self._lock:
                    if self._closing:
                        return
                    self._kill_cancelled()
                    self._dispatch()
                    waitables, timeout = self._waitables()
                ready = connection.wait(waitables, timeout)
                with self._lock:
                    if self._closing:
                        return
                    self._collect(set(ready))
                    self._enforce_deadlines()
        except BaseException as exc:  # handed to the caller of run()
            self._fatal = exc
            self._results.put(None)

    def _kill_cancelled(self) -> None:
        """Kill the workers that run a task of a cancelled batch."""
        if not self._cancelled:
            return
        for worker in list(self._workers):
            if worker.task is not None and worker.task.batch in self._cancelled:
                worker.task = None
                self._remove(worker, kill=True)
        self._dropped |= self._cancelled
        self._cancelled.clear()

    def _waitables(self) -> tuple[list[Any], float | None]:
        """Return what the dispatcher sleeps on and for how long at most."""
        now = time.monotonic()
        waitables: list[Any] = [self._wake_recv]
        deadlines: list[float] = []
        for worker in self._workers + self._leaving:
            waitables.append(worker.process.sentinel)
            if worker.exit_by is not None:
                deadlines.append(worker.exit_by)
                continue
            waitables.append(worker.conn)
            if worker.task is not None and self.deadline_s is not None:
                deadlines.append(worker.started_at + self.deadline_s)
            elif not worker.ready and self.startup_timeout_s is not None:
                deadlines.append(worker.spawned_at + self.startup_timeout_s)
        if not deadlines:
            return waitables, None
        return waitables, max(0.0, min(deadlines) - now) + 0.01

    def _dispatch(self) -> None:
        """Give queued tasks to idle workers and start workers for the rest."""
        limit = min(self.n_workers, self._max_running or self.n_workers)
        running = sum(worker.task is not None for worker in self._workers)
        idle = [w for w in self._workers if w.ready and w.task is None]
        while self._queue and running < limit and idle:
            worker = idle[-1]
            if self._assign(worker, self._queue.popleft()):
                running += 1
                idle.pop()
            elif worker not in self._workers:
                idle.pop()
        starting = sum(not worker.ready for worker in self._workers)
        wanted = min(len(self._queue), limit - running) - starting
        for _ in range(min(wanted, self.n_workers - len(self._workers))):
            self._spawn()

    def _spawn(self) -> None:
        """Start one worker process."""
        parent_conn, child_conn = self._context.Pipe(duplex=True)
        process = self._context.Process(
            target=_worker_main,
            args=(child_conn, self.initializer, self.initargs),
            name="nas-worker",
        )
        process.start()
        child_conn.close()
        if process.pid is not None:
            self.pids.append(process.pid)
        self._workers.append(_Worker(process, parent_conn, time.monotonic()))

    def _assign(self, worker: _Worker, task: _Task) -> bool:
        """Send ``task`` to the idle ``worker``; tell whether it is running now."""
        if task.payload is None:
            try:
                task.payload = pickle.dumps((task.function, task.args))
            except Exception:  # reported as the outcome of the task
                self._finish(task, TaskOutcome("error", message=traceback.format_exc()))
                return False
        try:
            worker.conn.send((task.task_id, task.payload))
        except (OSError, ValueError):
            # The worker died while idle: the task was not started, it goes to another one.
            self._queue.appendleft(task)
            self._remove(worker, kill=True)
            return False
        task.attempts += 1
        worker.task = task
        worker.started_at = time.monotonic()
        return True

    def _collect(self, ready: set[Any]) -> None:
        """Read the messages of the workers that have some and notice the ones that died."""
        if self._wake_recv in ready:
            assert self._wake_recv is not None
            while self._wake_recv.poll():
                self._wake_recv.recv_bytes()
            self._wake_pending = False
        for worker in list(self._workers):
            if worker.conn in ready or worker.process.sentinel in ready:
                self._read(worker)
        for worker in list(self._leaving):
            if not worker.process.is_alive():
                self._leaving.remove(worker)
                self._release(worker)

    def _read(self, worker: _Worker) -> None:
        """Process the pending messages of ``worker`` and notice that it died."""
        gone = False
        try:
            while worker.conn.poll():
                self._handle(worker, worker.conn.recv())
        except (EOFError, OSError):
            gone = True
        if worker in self._workers and (gone or not worker.process.is_alive()):
            self._worker_died(worker)

    def _handle(self, worker: _Worker, message: tuple[Any, ...]) -> None:
        """Process one message of a worker."""
        kind = message[0]
        if kind == "ready":
            worker.ready = True
            self._failed_starts = 0
        elif kind == "init_error":
            raise PoolError(f"the initializer of a worker process failed:\n{message[1]}")
        elif kind == "done":
            task = worker.task
            if task is None or task.task_id != message[1]:
                return
            seconds = time.monotonic() - worker.started_at
            status = "ok" if message[2] else "error"
            outcome = TaskOutcome(status, seconds=seconds, attempts=task.attempts)
            if message[2]:
                outcome.value = message[3]
            else:
                outcome.message = str(message[3])
            worker.task = None
            worker.tasks_done += 1
            self._finish(task, outcome)
            if self.max_tasks_per_worker and worker.tasks_done >= self.max_tasks_per_worker:
                self._workers.remove(worker)
                self._tell_to_exit(worker)
                self._leaving.append(worker)

    def _worker_died(self, worker: _Worker) -> None:
        """Handle a worker that died on its own: retry its task once, then report it."""
        task = worker.task
        worker.task = None
        _kill(worker.process)
        code = worker.process.exitcode
        self._remove(worker, kill=False)
        if task is None:
            if not worker.ready:
                self._failed_start(f"a worker process died while starting (exit code {code})")
            return
        if task.batch in self._cancelled or task.batch in self._dropped:
            return
        self.deaths += 1
        if task.attempts < 2:
            self._queue.appendleft(task)
            return
        seconds = time.monotonic() - worker.started_at
        message = f"worker process died (exit code {code}) in {task.attempts} attempts"
        self._finish(task, TaskOutcome("died", message=message, seconds=seconds, attempts=2))

    def _enforce_deadlines(self) -> None:
        """Kill the workers whose task, start or exit is overdue."""
        now = time.monotonic()
        for worker in list(self._workers):
            if worker.task is not None and self.deadline_s is not None:
                if now - worker.started_at <= self.deadline_s:
                    continue
                # A result that arrived in the meantime counts: the dispatcher may be late.
                self._read(worker)
            task = worker.task
            if worker not in self._workers:
                continue
            if task is not None and self.deadline_s is not None:
                seconds = now - worker.started_at
                if seconds > self.deadline_s:
                    worker.task = None
                    self._remove(worker, kill=True)
                    self.timeouts += 1
                    message = f"killed by the parent after {seconds:.0f} s"
                    outcome = TaskOutcome("timeout", message=message, seconds=seconds)
                    outcome.attempts = task.attempts
                    self._finish(task, outcome)
            elif not worker.ready and self.startup_timeout_s is not None:
                if now - worker.spawned_at > self.startup_timeout_s:
                    self._remove(worker, kill=True)
                    self._failed_start(
                        f"a worker process did not start within {self.startup_timeout_s:.0f} s"
                    )
        for worker in list(self._leaving):
            if worker.exit_by is not None and now > worker.exit_by:
                self._leaving.remove(worker)
                _kill(worker.process)
                self._release(worker)

    def _failed_start(self, reason: str) -> None:
        """Count a worker that did not come up; give up after several in a row."""
        self._failed_starts += 1
        if self._failed_starts >= MAX_FAILED_STARTS:
            raise PoolError(f"{reason}; {self._failed_starts} starts failed in a row")

    def _finish(self, task: _Task, outcome: TaskOutcome) -> None:
        """Hand the outcome of ``task`` to the caller of :meth:`run`."""
        self._results.put((task.batch, task.key, outcome))

    def _tell_to_exit(self, worker: _Worker) -> None:
        """Ask an idle worker to exit; it has :data:`EXIT_GRACE_S` to do so."""
        worker.exit_by = time.monotonic() + EXIT_GRACE_S
        with contextlib.suppress(OSError, ValueError):
            worker.conn.send(None)

    def _remove(self, worker: _Worker, kill: bool) -> None:
        """Take ``worker`` out of the pool, killing its process (group) if asked to."""
        for group in (self._workers, self._leaving):
            if worker in group:
                group.remove(worker)
        if kill:
            _kill(worker.process)
        self._release(worker)

    def _release(self, worker: _Worker) -> None:
        """Free the pipe and the process handle of a worker that is gone."""
        with contextlib.suppress(OSError, ValueError):
            worker.conn.close()
        with contextlib.suppress(OSError, ValueError, AttributeError):
            worker.process.close()
