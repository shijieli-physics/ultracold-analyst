"""Offline cancellation must drain scheduled writes without submitting more."""

from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock
import multiprocessing as mp
import numpy as np

from ultracold_analyst.batch_processing import ProcessingCancelled, ordered_results


def _publish_test_file(task):
    directory, index = task
    path = Path(directory) / f"{index}.txt"
    partial = path.with_suffix(".partial")
    partial.write_text(str(index))
    partial.replace(path)
    return index


class BatchProcessingTests(unittest.TestCase):
    def test_cancel_drains_bounded_inflight_writes_and_keeps_completed_files(self):
        with tempfile.TemporaryDirectory() as directory:
            cancel = threading.Event()
            progress = []
            results = ordered_results(
                _publish_test_file, [(directory, i) for i in range(12)], 2,
                progress=lambda *values: progress.append(values),
                cancelled=cancel.is_set,
            )
            self.assertEqual(next(results), 0)
            cancel.set()
            with self.assertRaises(ProcessingCancelled):
                next(results)
            self.assertEqual(sorted(p.name for p in Path(directory).iterdir()), ["0.txt", "1.txt"])
            self.assertEqual(progress[0][1:], (0, 12))
            self.assertEqual(progress[-1][1:], (1, 12))

    def test_pre_cancelled_batch_creates_no_files(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ProcessingCancelled):
                list(ordered_results(_publish_test_file, [(directory, 0)], 1, cancelled=lambda: True))
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_weighted_progress_and_order_are_preserved(self):
        values = []
        result = list(ordered_results(
            pow, [(2, 3), (3, 2)], 1, unpack=True,
            weights=[10, 4], progress=lambda *args: values.append(args),
        ))
        self.assertEqual(result, [8, 9])
        self.assertEqual([item[1:] for item in values], [(0, 14), (10, 14), (14, 14)])

    def test_spawned_processors_match_serial_results(self):
        from ultracold_analyst.txy692 import G2Processor_t, XYProcessor_t
        from ultracold_analyst import batch_processing
        context = mp.get_context("spawn")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            event_dir = root / "events"
            event_dir.mkdir()
            for index in range(20):
                events = np.array([[.2 + index * .001, 0., 0.], [.6 + index * .001, .1, -.1]])
                np.save(event_dir / f"{index:02d}.npy", events)
            def processors():
                return (
                    G2Processor_t([1., 1., 1.], event_dir, 4, [0., 1.], 1., .1, 0, endwith=".npy", x_range=[-1., 1.], y_range=[-1., 1.]),
                    XYProcessor_t(event_dir, [0., 1.], [-1., 1.], [-1., 1.], [2, 2], 2, endwith=".npy"),
                )
            serial, parallel = processors(), processors()
            with mock.patch.object(mp, "cpu_count", return_value=1):
                expected = [processor.run() for processor in serial]
            with mock.patch.object(mp, "cpu_count", return_value=2), mock.patch.object(batch_processing.mp, "Pool", side_effect=context.Pool):
                observed = [processor.run() for processor in parallel]
            for old, new in zip(expected, observed):
                for first, second in zip(old, new):
                    np.testing.assert_array_equal(first, second)
            np.testing.assert_array_equal(serial[1].point_cloud_tuv, parallel[1].point_cloud_tuv)
