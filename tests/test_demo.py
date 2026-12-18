"""Reproducible event-level demonstration and regression tests."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ultracold_analyst import batch_processing, demo


class TimingControlTest(unittest.TestCase):
    def test_only_shot_membership_changes(self):
        shots = demo.make_shots()
        def rows(key):
            events = shots[key].reshape(-1, 3)
            return events[events[:, 0].argsort()]
        np.testing.assert_array_equal(rows("paired"), rows("shuffled"))

    def test_examples_through_file_readers(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(batch_processing, "_max_workers", 1):
            root = Path(folder) / "samples"
            demo.write_demo(root)
            with self.assertRaises(FileExistsError):
                demo.write_demo(root)
            paired, t, peak, err = demo.analyze(root / "paired")
            shuffled, t2, control, err2 = demo.analyze(root / "shuffled")
            for a, b in zip(paired, shuffled):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(t, t2)
            self.assertAlmostEqual(t[0], 5e-6)
            self.assertAlmostEqual(peak[0], 1.1927, places=4)
            self.assertAlmostEqual(control[0], .9992, places=4)
            self.assertTrue(np.all(np.isfinite(err)) and np.all(np.isfinite(err2)))
