"""Bounded batch submission and cooperative cancellation for offline analysis."""

from collections import deque
import multiprocessing as mp


_worker_operation = None
_worker_unpack = False

# Worker-pool policy for offline analysis. The desktop default of four leaves
# headroom for the GUI; the operator can change it in the main window.
DEFAULT_MAX_WORKERS = 4
# Up to this many file tasks run in the calling thread: starting spawned
# workers (~0.1 s) costs more than it saves for a handful of files.
SMALL_JOB_TASKS = 4
_max_workers = DEFAULT_MAX_WORKERS


def set_max_workers(count):
    global _max_workers
    count = int(count)
    if count < 1:
        raise ValueError("the worker limit must be at least one")
    _max_workers = count


def max_workers():
    return _max_workers


def resolve_workers(task_count, *, small_job_tasks=SMALL_JOB_TASKS):
    """Processes to use for ``task_count`` independent tasks (1 = in-process)."""

    task_count = int(task_count)
    if task_count <= max(1, small_job_tasks):
        return 1
    return max(1, min(_max_workers, int(mp.cpu_count()), task_count))


def _initialize_worker(operation, unpack):
    global _worker_operation, _worker_unpack
    _worker_operation, _worker_unpack = operation, unpack


def _run_worker_task(task):
    return _worker_operation(*task) if _worker_unpack else _worker_operation(task)


class ProcessingCancelled(Exception):
    """The operator stopped an analysis at a task boundary."""


def check_cancelled(cancelled):
    if cancelled is not None and cancelled():
        raise ProcessingCancelled("Cancelled after active files finished")


def ordered_results(operation, tasks, workers, *, progress=None, cancelled=None,
                    stage="Processing", weights=None, unpack=False):
    """Yield results in input order with at most ``workers`` tasks in flight.

    Progress and cancellation stay in the calling coordinator, never in a
    pickled processor. On cancellation, already submitted work finishes before
    the pool is closed.
    """
    tasks = list(tasks)
    weights = [1] * len(tasks) if weights is None else list(weights)
    if len(weights) != len(tasks):
        raise ValueError("Every submitted task must have a progress weight")
    total = sum(weights)
    completed = 0
    if progress is not None:
        progress(stage, completed, total)
    check_cancelled(cancelled)
    if workers <= 1:
        for task, weight in zip(tasks, weights):
            check_cancelled(cancelled)
            result = operation(*task) if unpack else operation(task)
            check_cancelled(cancelled)
            completed += weight
            if progress is not None:
                progress(stage, completed, total)
            yield result
        return

    # Transfer the processor once per worker, not once per file. Its discovery
    # metadata may contain a large directory listing.
    pool = mp.Pool(workers, initializer=_initialize_worker, initargs=(operation, unpack))
    remaining = iter(zip(tasks, weights))
    pending = deque()

    def submit_one():
        try:
            task, weight = next(remaining)
        except StopIteration:
            return
        pending.append((pool.apply_async(_run_worker_task, args=(task,)), weight))

    try:
        for _ in range(workers):
            submit_one()
        while pending:
            check_cancelled(cancelled)
            future, weight = pending[0]
            try:
                result = future.get(timeout=0.05)
            except mp.TimeoutError:
                continue
            pending.popleft()
            check_cancelled(cancelled)
            completed += weight
            if progress is not None:
                progress(stage, completed, total)
            yield result
            check_cancelled(cancelled)
            submit_one()
    finally:
        # Never terminate an in-flight file write or hardware operation.
        pool.close()
        pool.join()
