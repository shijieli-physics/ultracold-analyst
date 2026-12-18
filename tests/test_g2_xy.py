"""Synthetic regression checks for the G2 and XY event-processing paths.

Run with:
    python -m unittest tests/test_g2_xy.py
"""

from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np


from ultracold_analyst import g2core1, txy692
from ultracold_analyst import batch_processing

from .g2_reference import same_shot, task_general


class G2AndXYRegressionTests(unittest.TestCase):
    def _write_events(self, directory, name, events):
        np.savetxt(Path(directory, name), np.asarray(events, dtype=np.float64), delimiter=",")

    def _g2_processor(self, directory, **overrides):
        arguments = dict(delta=[1.0, 1.0, 1.0], path=str(directory), bins=4,
                         t_range=[0.0, 1.0], k=1.0, cutoff=0.1, dim=0,
                         x_range=[-1.0, 1.0], y_range=[-1.0, 1.0])
        arguments.update(overrides)
        return txy692.G2Processor_t(**arguments)

    def test_cartesian_rotation_uses_counter_clockwise_positive_axis_convention(self):
        events = np.array([[0.25, 2.0, 3.0], [0.5, -4.0, 5.0]], dtype=np.float64)
        rotated = txy692.rotate_event_xy(events, 90.0)
        np.testing.assert_allclose(rotated[:, 0], events[:, 0], rtol=0, atol=0)
        np.testing.assert_allclose(rotated[:, 1:], [[3.0, -2.0], [5.0, 4.0]], atol=1e-15)
        np.testing.assert_array_equal(txy692.rotate_event_xy(events, 0.0), events)

    def test_txt_and_numpy_share_validation_but_use_separate_readers(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            expected = np.array([[0.1, 2., 3.], [0.2, 4., 5.]])
            np.savetxt(root / "plain.txt", expected[::-1, [1, 2, 0]], delimiter=",")
            (root / "empty.txt").write_text("")
            processors = (
                self._g2_processor(root, order="xyt"),
                txy692.XYProcessor_t(root, [0, 1], [-10, 10], [-10, 10],
                                    [4, 4], 4, order="xyt"),
            )
            for processor in processors:
                with mock.patch.object(txy692.np, "load", side_effect=AssertionError("TXT used NumPy reader")):
                    np.testing.assert_array_equal(processor._load_events("plain.txt"), expected)
                    self.assertEqual(processor._load_events("empty.txt").shape, (0, 3))
            copies = root / "numpy_files"
            copies.mkdir()
            np.save(copies / "plain.npy", expected)
            np.save(copies / "empty.npy", np.empty((0, 3)))
            for processor in (
                self._g2_processor(copies, endwith=".npy", order="xyt"),
                txy692.XYProcessor_t(copies, [0, 1], [-10, 10], [-10, 10],
                                    [4, 4], 4, endwith=".npy", order="xyt"),
            ):
                with mock.patch.object(txy692.np, "loadtxt", side_effect=AssertionError("NumPy used TXT reader")):
                    np.testing.assert_array_equal(processor._load_events("plain.npy"), expected)
                    self.assertEqual(processor._load_events("empty.npy").shape, (0, 3))
                with self.assertRaises(FileNotFoundError):
                    processor._load_events("missing.npy")
            self.assertEqual({p.name for p in copies.iterdir()}, {"plain.npy", "empty.npy"})
            (root / "bracket.txt").write_text("[0.1 2.0 3.0]\n")
            (root / "invalid.txt").write_text("0.1,nan,0.0\n")
            np.save(root / "invalid.npy", np.array([[0.1, np.nan, 0.0]]))
            for processor in (self._g2_processor(root),
                              txy692.XYProcessor_t(root, [0, 1], [-10, 10], [-10, 10], [4, 4], 4)):
                with self.assertRaises(ValueError):
                    processor._load_events("bracket.txt")
                for name in ("invalid.txt", "invalid.npy"):
                    with self.assertRaisesRegex(ValueError, "non-finite"):
                        processor._load_events(name)


    def test_g2_receives_rotated_u_v_events_before_spatial_selection(self):
        with tempfile.TemporaryDirectory(prefix="g2-rotation-") as directory:
            self._write_events(directory, "shot.txt", [[0.2, 0.25, 0.75], [0.6, -0.5, 0.25]])
            processor = self._g2_processor(
                directory, rotation_deg=90.0, x_range=[0.0, 1.0], y_range=[-0.3, 0.0],
            )
            selected = processor._selected_events("shot.txt")
            self.assertEqual(selected.shape, (1, 3))
            np.testing.assert_allclose(selected[0], [0.2, 0.75, -0.25], atol=1e-15)
            self.assertEqual(processor.diagnostics["rotation_deg"], 90.0)

    def test_same_and_cross_shot_include_final_event(self):
        delta = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        same_shot = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
        mixed_shot_first = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
        mixed_shot_second = np.array([[0.5, 0.0, 0.0]], dtype=np.float64)
        mixed_histogram = np.zeros(4, dtype=np.int64)
        calculator = g2core1.G2Calculator(delta, 4, 0.1, 0, mixed_histogram)

        self.assertEqual(list(calculator.task(same_shot)), [0, 0, 1, 0])
        calculator.task_2(mixed_shot_first, mixed_shot_second)
        self.assertTrue(np.array_equal(mixed_histogram, [0, 0, 1, 0]))

    def test_file_batches_cover_every_file_exactly_once(self):
        for file_count, expected_lengths in ((9, [9]), (10, [10]), (11, [11]), (23, [10, 10, 3])):
            with self.subTest(file_count=file_count):
                batches = txy692.G2Processor_t._build_file_batches(list(range(file_count)))
                self.assertEqual([len(batch) for batch in batches], expected_lengths)
                self.assertEqual([file for batch in batches for file in batch], list(range(file_count)))
                self.assertTrue(all(len(batch) >= 2 for batch in batches))

    def test_g2_run_processes_tail_and_marks_undefined_bins(self):
        with tempfile.TemporaryDirectory(prefix="g2-input-") as directory:
            for index in range(11):
                self._write_events(directory, f"shot-{index:02d}.txt",
                                   [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
            processor = self._g2_processor(directory)
            with mock.patch.object(batch_processing.mp, "cpu_count", return_value=1):
                x, y, error, same_shot_pairs = processor.run()

            self.assertEqual(x.shape, (4,))
            self.assertEqual(y.shape, (4,))
            self.assertEqual(error.shape, (4,))
            self.assertEqual(same_shot_pairs.dtype, np.int64)
            self.assertEqual(processor.files_discovered, 11)
            self.assertEqual(processor.files_processed, 11)
            self.assertEqual(sum(map(len, processor.file_batches)), 11)
            self.assertEqual([len(batch) for batch in processor.file_batches], [11])
            self.assertTrue(processor.valid_mixed_bins[2])
            self.assertTrue(np.isnan(y[0]))

    def test_no_mixed_denominator_returns_raw_counts_and_marks_g2_undefined(self):
        with tempfile.TemporaryDirectory(prefix="g2-empty-baseline-") as directory:
            self._write_events(directory, "shot-a.txt", [[0.5, 0.0, 0.0]])
            self._write_events(directory, "shot-b.txt", [[0.5, 0.0, 0.0]])
            processor = self._g2_processor(directory)
            with mock.patch.object(batch_processing.mp, "cpu_count", return_value=1):
                _, normalized, error, raw_counts = processor.run()

            self.assertTrue(np.isnan(normalized).all())
            self.assertTrue(np.isnan(error).all())
            self.assertEqual(raw_counts.shape, (4,))
            self.assertEqual(processor.normalization_status,
                             "undefined_no_mixed_coincidences")
            self.assertEqual(processor.mixing_strategy, "global_fallback")

    def test_one_row_txt_and_numpy_match_without_writing_copies(self):
        with tempfile.TemporaryDirectory(prefix="g2-readers-") as directory:
            root = Path(directory)
            raw_event = np.array([[0.4, 0.2, 0.7]], dtype=np.float64)
            np.savetxt(root / "single.txt", raw_event, delimiter=",")
            np.save(root / "single.npy", raw_event)
            outputs = []
            for suffix in (".txt", ".npy"):
                processor = self._g2_processor(root, endwith=suffix, rotation_deg=37.0)
                histogram = np.zeros(4, dtype=np.int64)
                calculator = g2core1.G2Calculator(processor.delta, 4, 0.1, 0, histogram)
                outputs.append(same_shot(processor, f"single{suffix}", calculator))
            for txt, numpy in zip(*outputs):
                np.testing.assert_array_equal(txt, numpy)
            np.testing.assert_array_equal(np.load(root / "single.npy"), raw_event)
            np.testing.assert_allclose(np.loadtxt(root / "single.txt", delimiter=",").reshape(1, 3), raw_event)
            self.assertEqual({p.name for p in root.iterdir()}, {"single.txt", "single.npy"})

    def test_numpy_requires_explicit_selection_of_subdirectory(self):
        with tempfile.TemporaryDirectory(prefix="g2-numpy-run-") as directory:
            nested = Path(directory) / "np_cache"
            nested.mkdir()
            for name in ("shot-a.npy", "shot-b.npy"):
                np.save(nested / name, [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
            reader = self._g2_processor(nested, endwith=".npy")
            with mock.patch.object(batch_processing.mp, "cpu_count", return_value=1):
                _, normalized, _, _ = reader.run()
            self.assertEqual(txy692._event_source(directory, ".npy")[1], [])
            with self.assertRaisesRegex(ValueError, "No event files"):
                txy692.XYProcessor_t(directory, [0, 1], [-1, 1], [-1, 1],
                                    [2, 2], 2, endwith=".npy").run()
            self.assertEqual(Path(reader.load_path), nested)
            self.assertEqual(reader.files_discovered, 2)
            self.assertTrue(np.isfinite(normalized[2]))


    def test_invalid_dimensions_ranges_and_unsorted_core_input_fail(self):
        with self.assertRaisesRegex(ValueError, "dim"):
            self._g2_processor(".", dim=3)
        with self.assertRaisesRegex(ValueError, "t_range"):
            self._g2_processor(".", t_range=[1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "order"):
            self._g2_processor(".", order="abc")
        with self.assertRaisesRegex(ValueError, "bins"):
            txy692.XYProcessor_t(".", [0.0, 1.0], [-1.0, 1.0], [-1.0, 1.0], [2, 0], 2)
        with self.assertRaisesRegex(ValueError, "rotation_deg"):
            self._g2_processor(".", rotation_deg=np.nan)
        with self.assertRaisesRegex(ValueError, "rotation_deg"):
            txy692.XYProcessor_t(
                ".", [0.0, 1.0], [-1.0, 1.0], [-1.0, 1.0], [2, 2], 2,
                rotation_deg=np.inf,
            )

        histogram = np.zeros(4, dtype=np.int64)
        calculator = g2core1.G2Calculator(np.array([1.0, 1.0, 1.0]), 4, 0.1, 0, histogram)
        with self.assertRaisesRegex(ValueError, "sorted"):
            calculator.task(np.array([[0.5, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64))

    def test_xy_histogram_conserves_accepted_event_counts(self):
        with tempfile.TemporaryDirectory(prefix="xy-input-") as directory:
            self._write_events(directory, "shot-a.txt", [[0.2, -0.5, -0.5], [0.8, 0.5, 0.5]])
            self._write_events(directory, "shot-b.txt", [[0.4, -0.5, 0.5], [0.6, 0.5, -0.5]])
            processor = txy692.XYProcessor_t(str(directory), [0.0, 1.0], [-1.0, 1.0], [-1.0, 1.0],
                                              [2, 2], 2, trig=0)
            with mock.patch.object(batch_processing.mp, "cpu_count", return_value=1):
                density_2d, _, _, density_t, _, _ = processor.run()

            binsize_x = 1000.0
            binsize_y = 1000.0
            binsize_t = 500.0
            reconstructed_xy_count = density_2d.sum() * processor.accepted_file_count * binsize_x * binsize_y * 1000
            reconstructed_t_count = density_t.sum() * processor.accepted_file_count * binsize_t
            self.assertEqual(processor.accepted_event_count, 4)
            self.assertEqual(processor.point_cloud_tuv.shape, (4, 3))
            self.assertEqual(processor.diagnostics["point_cloud_sample_count"], 4)
            self.assertAlmostEqual(reconstructed_xy_count, 4.0)
            self.assertAlmostEqual(reconstructed_t_count, 4.0)

    def test_xy_accepts_one_selected_text_or_numpy_file(self):
        with tempfile.TemporaryDirectory(prefix="xy-selected-file-") as directory:
            root = Path(directory)
            events = np.array(
                [[0.2, -0.5, -0.5], [0.8, 0.5, 0.5]], dtype=np.float64,
            )
            text_path = root / "selected.txt"
            numpy_path = root / "selected.npy"
            np.savetxt(text_path, events, delimiter=",")
            np.save(numpy_path, events)

            for path, suffix in (
                (text_path, ".txt"),
                (numpy_path, ".npy"),
            ):
                with self.subTest(path=path.name):
                    processor = txy692.XYProcessor_t(
                        str(path), [0.0, 1.0], [-1.0, 1.0], [-1.0, 1.0],
                        [2, 2], 2, endwith=suffix, trig=0,
                    )
                    with mock.patch.object(batch_processing.mp, "cpu_count", return_value=1):
                        processor.run()
                    self.assertEqual(processor.files_discovered, 1)
                    self.assertEqual(processor.files_processed, 1)
                    self.assertEqual(processor.accepted_event_count, 2)

    def test_numpy_folder_reads_direct_children_and_g2_keeps_two_shot_gate(self):
        with tempfile.TemporaryDirectory(prefix="selected-folder-") as directory:
            root = Path(directory)
            events = np.array(
                [[0.2, -0.5, -0.5], [0.8, 0.5, 0.5]], dtype=np.float64,
            )
            np.save(root / "shot-a.npy", events)
            np.save(root / "shot-b.npy", events)
            processor = txy692.XYProcessor_t(
                str(root), [0.0, 1.0], [-1.0, 1.0], [-1.0, 1.0],
                [2, 2], 2, endwith=".npy", trig=0,
            )
            with mock.patch.object(batch_processing.mp, "cpu_count", return_value=1):
                processor.run()
            self.assertEqual(processor.files_discovered, 2)

            text_path = root / "only-shot.txt"
            np.savetxt(text_path, events, delimiter=",")
            g2 = self._g2_processor(text_path)
            with self.assertRaisesRegex(ValueError, "At least two event files"):
                g2.run()

    def test_point_cloud_sample_is_deterministic_and_bounded(self):
        processor = txy692.XYProcessor_t(
            ".", [0.0, 1.0], [-1.0, 1.0], [-1.0, 1.0], [2, 2], 2,
        )
        events = np.column_stack((
            np.linspace(0.0, 1.0, 1000, endpoint=False),
            np.linspace(-0.9, 0.9, 1000),
            np.linspace(0.8, -0.8, 1000),
        ))
        first_points, first_priorities = processor._sample_point_cloud(
            events, "shot-1.txt", max_points=73
        )
        second_points, second_priorities = processor._sample_point_cloud(
            events, "shot-1.txt", max_points=73
        )
        self.assertEqual(first_points.shape, (73, 3))
        np.testing.assert_array_equal(first_points, second_points)
        np.testing.assert_array_equal(first_priorities, second_priorities)
        self.assertEqual(first_points.dtype, np.float32)

    def test_xy_histograms_are_built_in_rotated_u_v_frame(self):
        events = np.array([[0.25, 0.25, 0.75], [0.75, -0.75, -0.25]], dtype=np.float64)
        processor = txy692.XYProcessor_t(
            ".", [0.0, 1.0], [-1.0, 1.0], [-1.0, 1.0], [2, 2], 2,
            trig=0, rotation_deg=90.0,
        )
        hist_2d, hist_t, hist_tu, hist_tv = processor.histogram_events(events)
        np.testing.assert_array_equal(hist_2d, [[0, 1], [1, 0]])
        np.testing.assert_array_equal(hist_t, [1, 1])
        np.testing.assert_array_equal(hist_tu, [[0, 1], [1, 0]])
        np.testing.assert_array_equal(hist_tv, [[1, 0], [0, 1]])

    def test_xy_time_window_is_half_open_for_both_histograms(self):
        events = np.array(
            [[0.5, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64,
        )
        hist_2d = np.zeros((2, 2), dtype=np.int64)
        hist_t = np.zeros(2, dtype=np.int64)
        g2core1.histogram(
            events,
            hist_2d,
            hist_t,
            2,
            2,
            2,
            np.array([0.0, 1.0]),
            np.array([-1.0, 1.0]),
            np.array([-1.0, 1.0]),
        )
        self.assertEqual(hist_t.sum(), 1)
        self.assertEqual(hist_2d.sum(), 1)

        with tempfile.TemporaryDirectory(prefix="xy-upper-bound-") as directory:
            self._write_events(directory, "shot.txt", events)
            processor = txy692.XYProcessor_t(
                directory, [0.0, 1.0], [-1.0, 1.0], [-1.0, 1.0], [2, 2], 2,
                trig=0,
            )
            with mock.patch.object(batch_processing.mp, "cpu_count", return_value=1):
                density_2d, _, _, density_t, _, _ = processor.run()
            self.assertEqual(processor.accepted_event_count, 1)
            self.assertGreater(density_2d.sum(), 0.0)
            self.assertGreater(density_t.sum(), 0.0)

    def test_joint_projections_match_numpy_at_bin_edges_and_neighbors(self):
        rng = np.random.default_rng(710)
        ranges = [(0.21, 0.39), (-0.04, 0.03), (-0.03, 0.02)]
        bins = [13, 9, 7]
        events = rng.uniform([a for a, b in ranges], [b for a, b in ranges], (2000, 3))
        boundary = []
        for axis, ((low, high), count) in enumerate(zip(ranges, bins)):
            for edge in np.linspace(low, high, count + 1):
                for value in (np.nextafter(edge, -np.inf), edge, np.nextafter(edge, np.inf)):
                    point = [0.3, 0.0, 0.0]
                    point[axis] = value
                    boundary.append(point)
        events = np.concatenate((events, boundary))
        for angle in (0.0, 27.0):
            processor = txy692.XYProcessor_t('.', ranges[0], ranges[1], ranges[2], bins[1:], bins[0], rotation_deg=angle)
            _, _, tx, ty, selected = processor.histogram_events(events, return_selected=True)
            np.testing.assert_array_equal(tx, np.histogram2d(selected[:, 0], selected[:, 1], bins=bins[:2], range=ranges[:2])[0])
            np.testing.assert_array_equal(ty, np.histogram2d(selected[:, 0], selected[:, 2], bins=[bins[0], bins[2]], range=[ranges[0], ranges[2]])[0])

    def test_blocked_global_mixing_preserves_every_ordered_pair_and_normalization(self):
        with tempfile.TemporaryDirectory() as directory:
            files = []
            for index in range(7):
                file = f'{index}.txt'
                events = [[0.2 + 0.09 * j + index * .001, .01 * index, -.01 * j] for j in range(index)]
                self._write_events(directory, file, np.asarray(events).reshape(-1, 3))
                files.append(file)
            for exponent in (0.0, 0.7, 2.0):
                for dim in (0, 1, 2):
                    processor = self._g2_processor(directory, k=exponent, dim=dim, rotation_deg=23.0)
                    reference = task_general(processor, files, processor._mixed_indices(len(files)))
                    reports = []
                    with mock.patch.object(txy692, 'GLOBAL_MIXING_TARGET_BYTES', 96), mock.patch.object(processor, '_mixed_indices', side_effect=AssertionError('quadratic index allocation')):
                        mixed, weight, per_file = processor._global_mixed_baseline(files, reference[2], progress=lambda *args: reports.append(args))
                    self.assertIsNone(per_file)
                    np.testing.assert_array_equal(mixed, reference[1])
                    np.testing.assert_allclose(weight, reference[3], rtol=1e-14)
                    self.assertEqual(reports[-1][1:], (42, 42))
                    self.assertLessEqual(processor.global_peak_selected_bytes, 2 * 6 * 24)



if __name__ == "__main__":
    unittest.main()
