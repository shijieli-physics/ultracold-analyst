"""Workers interface components."""

from __future__ import annotations

from .gui_runtime import QtCore
from .batch_processing import ProcessingCancelled
import threading
import time


class OneShotWorker(QtCore.QObject):
    """Run one blocking operation in a QThread and return its Python result."""

    succeeded = QtCore.Signal(object)
    failed = QtCore.Signal(object)
    finished = QtCore.Signal()
    progress = QtCore.Signal(object)

    def __init__(self, operation, *, cancel_event=None, with_progress=False):
        super().__init__()
        self.operation = operation
        self.cancel_event = cancel_event
        self.with_progress = with_progress
        self._owner_thread = QtCore.QCoreApplication.instance().thread()

    @QtCore.Slot()
    def run(self):
        try:
            if self.with_progress:
                last_report, last_stage = 0.0, None

                def report(stage, done, total):
                    nonlocal last_report, last_stage
                    now = time.monotonic()
                    if stage != last_stage or done == total or now - last_report >= 0.075:
                        self.progress.emit((stage, done, total))
                        last_report, last_stage = now, stage

                result = self.operation(
                    report,
                    self.cancel_event.is_set,
                )
            else:
                result = self.operation()
        except Exception as exc:
            self.failed.emit(exc)
        else:
            self.succeeded.emit(result)
        finally:
            # Return ownership before stopping the thread. PySide's QObject
            # destructor can acquire the GIL while holding Qt's connection
            # mutex; destroying it on the worker thread can deadlock a GUI
            # toolbar update. Deletion is therefore done on the GUI thread.
            self.moveToThread(self._owner_thread)
            self.finished.emit()


class AsyncBatchMixin:
    """Coordinate a CPU batch outside the GUI thread without changing its pool."""

    def _init_async_batch(self):
        self._batch_thread = None
        self._batch_worker = None
        self._batch_outcome = None
        self._batch_callbacks = None
        self._batch_cancel = None

    @property
    def batch_running(self):
        # Treat a scheduled-but-not-yet-started thread as active as well. This
        # closes the short race in which the user could start a second batch or
        # close the application immediately after clicking the process button.
        return self._batch_thread is not None

    def _start_async_batch(self, operation, on_success, on_failure, *, with_progress=False):
        if self.batch_running:
            raise RuntimeError("A calculation is already running in this module")
        thread = QtCore.QThread(self)
        self._batch_cancel = threading.Event()
        worker = OneShotWorker(operation, cancel_event=self._batch_cancel, with_progress=with_progress)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        # Mixin methods also need explicit queued delivery; AutoConnection
        # can otherwise execute an inherited Python callback on the sender.
        worker.succeeded.connect(self._record_batch_success, QtCore.Qt.ConnectionType.QueuedConnection)
        worker.failed.connect(self._record_batch_failure, QtCore.Qt.ConnectionType.QueuedConnection)
        worker.progress.connect(self._show_batch_progress, QtCore.Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit)
        thread.finished.connect(self._async_batch_finished, QtCore.Qt.ConnectionType.QueuedConnection)
        self._batch_thread = thread
        self._batch_worker = worker
        self._batch_callbacks = on_success, on_failure
        self._batch_outcome = None
        self._set_batch_running(True)
        if with_progress and hasattr(self, "batch_progress"):
            self.batch_progress.start()
        thread.start()

    def cancel_batch(self):
        if self.batch_running and self._batch_cancel is not None:
            self._batch_cancel.set()
            if hasattr(self, "batch_progress"):
                self.batch_progress.cancelling()

    @QtCore.Slot(object)
    def _show_batch_progress(self, progress):
        if hasattr(self, "batch_progress"):
            self.batch_progress.update_progress(*progress)

    @QtCore.Slot(object)
    def _record_batch_success(self, result):
        self._batch_outcome = (True, result)

    @QtCore.Slot(object)
    def _record_batch_failure(self, error):
        self._batch_outcome = (False, error)

    @QtCore.Slot()
    def _async_batch_finished(self):
        thread = self._batch_thread
        worker = self._batch_worker
        try:
            # Present only after run() has returned and the native thread has
            # exited. No worker destruction can race this plot/widget update.
            if self._batch_outcome is not None:
                succeeded, payload = self._batch_outcome
                self._batch_callbacks[0 if succeeded else 1](payload)
        finally:
            if hasattr(self, "batch_progress") and worker.with_progress:
                outcome = self._batch_outcome
                self.batch_progress.finish(
                    "Cancelled" if outcome and isinstance(outcome[1], ProcessingCancelled)
                    else "Complete" if outcome and outcome[0] else "Failed"
                )
            worker.deleteLater()
            self._batch_worker = None
            self._batch_thread = None
            self._batch_outcome = None
            self._batch_callbacks = None
            self._batch_cancel = None
            self._set_batch_running(False)
            thread.deleteLater()


class CalculationQueue(QtCore.QObject, AsyncBatchMixin):
    """Serial background calculations; every submitted job is retained."""

    changed = QtCore.Signal()

    def __init__(self, parent):
        super().__init__(parent)
        from collections import deque
        self._jobs = deque()
        self._callbacks = None
        self.active_label = ""
        self._submitted = None
        self._started = None
        self.last_duration_s = None
        self._init_async_batch()

    @property
    def busy(self):
        return self.batch_running or bool(self._jobs)

    @property
    def pending_count(self):
        return len(self._jobs)

    @property
    def age_s(self):
        return max(0.0, time.monotonic() - self._submitted) if self._submitted is not None else 0.0

    def submit(self, operation, succeeded, failed, *, label=""):
        self._jobs.append((operation, succeeded, failed, label, time.monotonic()))
        self._start_next()
        self.changed.emit()

    def _start_next(self):
        if not self.batch_running and self._jobs:
            operation, succeeded, failed, self.active_label, self._submitted = self._jobs.popleft()
            self._started = time.monotonic()
            self._callbacks = succeeded, failed
            self._start_async_batch(operation, self._succeeded, self._failed)

    @QtCore.Slot(object)
    def _succeeded(self, result):
        self._callbacks[0](result)

    @QtCore.Slot(object)
    def _failed(self, error):
        self._callbacks[1](error)

    def _set_batch_running(self, running):
        if not running:
            if self._started is not None:
                self.last_duration_s = time.monotonic() - self._started
            self._callbacks = None
            self.active_label = ""
            self._submitted = self._started = None
            self._start_next()
        self.changed.emit()
