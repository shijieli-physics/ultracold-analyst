"""The pooled cell-list G2 kernel must reproduce the pairwise kernel exactly."""

import itertools
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from ultracold_analyst import txy692
from ultracold_analyst.g2core1 import G2Calculator

from .g2_reference import task_general


def _pairwise_reference(shots, delta, bins, cutoff, dim):
    """Per-shot same counts and per-shot mixed counts from task/task_2."""

    delta = np.asarray(delta, dtype=np.float64)
    same = []
    for shot in shots:
        calculator = G2Calculator(delta, bins, cutoff, dim, np.zeros(bins, dtype=np.int64))
        same.append(np.asarray(calculator.task(shot), dtype=np.int64))
    cross = [np.zeros(bins, dtype=np.int64) for _ in shots]
    for first, second in itertools.permutations(range(len(shots)), 2):
        histogram = np.zeros(bins, dtype=np.int64)
        G2Calculator(delta, bins, cutoff, dim, histogram).task_2(shots[first], shots[second])
        cross[first] += histogram
        cross[second] += histogram
    return np.array(same), np.array(cross)


def _quantized_shots(rng, count, events, *, time_step, position_step, spread):
    """Shots on coarse grids, so ties and pairs exactly at the window edges occur."""

    shots = []
    for _ in range(count):
        n = int(rng.integers(0, events))
        t = np.sort(rng.integers(0, 400, n)) * time_step + 0.25
        u = rng.integers(-spread, spread + 1, n) * position_step
        v = rng.integers(-spread, spread + 1, n) * position_step
        shots.append(np.ascontiguousarray(np.column_stack((t, u, v))))
    return shots


class PooledKernelTests(unittest.TestCase):
    def assert_matches_reference(self, shots, delta, bins, cutoff, dim):
        same, cross = txy692.pooled_pair_histograms(shots, delta, bins, cutoff, dim)
        expected_same, expected_cross = _pairwise_reference(shots, delta, bins, cutoff, dim)
        np.testing.assert_array_equal(same, expected_same)
        np.testing.assert_array_equal(cross, expected_cross)
        self.assertTrue(np.all(cross.sum(axis=0) % 2 == 0))

    def test_quantized_edges_ties_and_all_axes(self):
        rng = np.random.default_rng(20260924)
        for dim in (0, 1, 2):
            for cutoff in (0.0, 1e-4):
                shots = _quantized_shots(rng, 5, 120, time_step=1e-4, position_step=1e-4, spread=6)
                # Windows are exact multiples of the grid steps: many pairs sit
                # exactly on |Δ| == delta, and equal times are common.
                self.assert_matches_reference(shots, [5e-4, 2e-4, 3e-4], 7, cutoff, dim)

    def test_continuous_events_and_large_or_tiny_windows(self):
        rng = np.random.default_rng(7)
        shots = [np.ascontiguousarray(np.column_stack((
            np.sort(rng.uniform(0.25, 0.35, n)), rng.normal(0, 4e-3, n), rng.normal(0, 4e-3, n),
        ))) for n in (0, 1, 300, 450)]
        for delta in ([2e-3, 1e-4, 1e-4], [5e-2, 0.2, 0.2], [1e-3, 1e-9, 1e-9], [1e-2, 5e-3, 1e-4]):
            for dim in (0, 1, 2):
                self.assert_matches_reference(shots, delta, 20, 0.0, dim)

    def test_empty_and_single_event_pools(self):
        empty = np.empty((0, 3))
        same, cross = txy692.pooled_pair_histograms([empty, empty], [1e-3, 1e-3, 1e-3], 4, 0.0, 0)
        self.assertEqual(same.shape, (2, 4))
        self.assertFalse(same.any() or cross.any())
        single = np.array([[0.3, 0.0, 0.0]])
        self.assert_matches_reference([single, single], [1e-3, 1e-3, 1e-3], 4, 0.0, 0)

    def test_chunked_calls_equal_one_pass_and_report_progress(self):
        rng = np.random.default_rng(3)
        shots = _quantized_shots(rng, 4, 200, time_step=1e-4, position_step=1e-4, spread=5)
        reference = txy692.pooled_pair_histograms(shots, [4e-4, 3e-4, 3e-4], 9, 0.0, 1)
        reports = []
        with mock.patch.object(txy692, "POOLED_CHUNK_EVENTS", 37):
            chunked = txy692.pooled_pair_histograms(
                shots, [4e-4, 3e-4, 3e-4], 9, 0.0, 1, progress=lambda *a: reports.append(a),
            )
        np.testing.assert_array_equal(chunked[0], reference[0])
        np.testing.assert_array_equal(chunked[1], reference[1])
        self.assertEqual(reports[-1][1], reports[-1][2])
        self.assertGreater(len(reports), 3)


class PooledProcessorTests(unittest.TestCase):
    def _write_shots(self, directory, shots):
        files = []
        for index, shot in enumerate(shots):
            name = f"shot_{index:02d}.txt"
            np.savetxt(Path(directory, name), shot.reshape(-1, 3), delimiter=",")
            files.append(name)
        return files

    def _processor(self, directory, **overrides):
        arguments = dict(delta=[4e-4, 3e-4, 3e-4], path=str(directory), bins=6, t_range=[0.0, 1.0],
                         k=1.3, cutoff=0.0, dim=0, x_range=[-1.0, 1.0], y_range=[-1.0, 1.0])
        arguments.update(overrides)
        return txy692.G2Processor_t(**arguments)

    def test_task_batch_equals_task_general(self):
        rng = np.random.default_rng(11)
        shots = _quantized_shots(rng, 6, 150, time_step=1e-4, position_step=1e-4, spread=5)
        with tempfile.TemporaryDirectory() as directory:
            files = self._write_shots(directory, shots)
            for dim in (0, 1, 2):
                processor = self._processor(directory, dim=dim, rotation_deg=17.0)
                legacy = task_general(processor, files, processor._mixed_indices(len(files)))
                pooled = processor.task_batch(files)
                np.testing.assert_array_equal(pooled[0], legacy[0])
                np.testing.assert_array_equal(pooled[1], legacy[1])
                self.assertEqual(pooled[2], legacy[2])
                self.assertEqual(pooled[3], legacy[3])  # bit-identical weight
                np.testing.assert_array_equal(np.array(pooled[4]), np.array(legacy[4]))

    def test_global_pooled_and_blocked_paths_agree(self):
        rng = np.random.default_rng(5)
        shots = _quantized_shots(rng, 9, 40, time_step=1e-4, position_step=1e-4, spread=3)
        with tempfile.TemporaryDirectory() as directory:
            files = self._write_shots(directory, shots)
            processor = self._processor(directory)
            lengths = [len(processor._selected_events(file)) for file in files]
            pooled = processor._global_mixed_baseline(files, lengths)
            with mock.patch.object(txy692, "GLOBAL_MIXING_TARGET_BYTES", 96):
                blocked = processor._global_mixed_baseline(files, lengths)
            np.testing.assert_array_equal(pooled[0], blocked[0])
            np.testing.assert_allclose(pooled[1], blocked[1], rtol=1e-14)
            self.assertIsNotNone(pooled[2])
            self.assertIsNone(blocked[2])

    def test_jackknife_matches_explicit_leave_one_out_runs(self):
        rng = np.random.default_rng(9)
        shots = [np.ascontiguousarray(np.column_stack((
            np.sort(rng.uniform(0.2, 0.3, n)), rng.normal(0, 2e-3, n), rng.normal(0, 2e-3, n),
        ))) for n in rng.integers(150, 260, 5)]
        with tempfile.TemporaryDirectory() as directory:
            files = self._write_shots(directory, shots)
            options = dict(delta=[5e-3, 2e-3, 2e-3], bins=5, k=1.0)
            processor = self._processor(directory, **options)
            _x, g2, _err, _G2 = processor.run()
            jackknife = processor.g2_error_jackknife
            estimates = []
            for left_out in files:
                with tempfile.TemporaryDirectory() as subset:
                    for file in files:
                        if file != left_out:
                            Path(subset, file).write_bytes(Path(directory, file).read_bytes())
                    estimates.append(self._processor(subset, **options).run()[1])
            estimates = np.array(estimates)
            expected = np.sqrt((len(files) - 1) / len(files)
                               * np.sum((estimates - estimates.mean(axis=0)) ** 2, axis=0))
            np.testing.assert_allclose(jackknife, expected, rtol=1e-10)
            self.assertTrue(np.all(np.isfinite(g2)))


if __name__ == "__main__":
    unittest.main()
