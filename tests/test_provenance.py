"""Data export with provenance sidecars."""

import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ultracold_analyst import __version__
from ultracold_analyst.provenance import export_g2, export_xy, file_manifest, sidecar_path


class ProvenanceExportTests(unittest.TestCase):
    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory(prefix="provenance-")
        self.root = Path(self._temporary.name)
        self.inputs = self.root / "uv"
        self.inputs.mkdir()
        for name, text in (("shot_1.txt", "0.3,0,0\n"), ("shot_2.txt", "0.31,1e-3,2e-3\n")):
            (self.inputs / name).write_text(text)

    def tearDown(self):
        self._temporary.cleanup()

    def test_g2_csv_keeps_nan_as_empty_and_sidecar_records_inputs(self):
        path = export_g2(
            self.root / "out" / "g2.csv",
            x=[1e-6, 2e-6], g2=[1.5, np.nan], g2_error=[0.1, np.nan], G2=[10, 0],
            parameters={"bins": 2, "k": 1.0},
            diagnostics={"normalization_factor": np.nan, "mixing_strategy": "batched"},
            directory=self.inputs, files=["shot_1.txt", "shot_2.txt"],
            selected_counts={"shot_1.txt": 1, "shot_2.txt": 1},
            extra_columns={"g2_error_jackknife": [0.2, np.nan]},
        )
        lines = path.read_text().splitlines()
        self.assertTrue(lines[0].startswith("# UltraCold Analyst"))
        rows = list(csv.reader(lines[1:]))
        self.assertEqual(rows[0], ["separation", "g2", "g2_error", "G2_counts", "g2_error_jackknife"])
        self.assertEqual(rows[2][1:3], ["", ""])
        self.assertEqual(float(rows[1][1]), 1.5)

        document = json.loads(sidecar_path(path).read_text())
        self.assertEqual(document["kind"], "g2")
        self.assertIsNone(document["diagnostics"]["normalization_factor"])
        self.assertEqual(document["software"]["version"], __version__)
        first = document["input_files"][0]
        self.assertEqual(first["file"], "shot_1.txt")
        self.assertEqual(first["selected_events"], 1)
        self.assertEqual(
            first["sha256"], hashlib.sha256((self.inputs / "shot_1.txt").read_bytes()).hexdigest()
        )

    def test_xy_npz_round_trips_and_missing_inputs_are_marked(self):
        hist = np.arange(6.0).reshape(2, 3)
        path = export_xy(
            self.root / "xy.npz",
            arrays={"density_uv_kHz_per_mm2": hist, "u_edges_m": np.linspace(0, 1, 3)},
            parameters={"bin_x": 2}, directory=self.inputs, files=["shot_1.txt", "gone.txt"],
            fits={"tof": {"status": "ok", "tof_T_uK": 1.5}},
            model_constants={"drop_distance_m": 0.45, "gravity_m_s2": 9.80665},
        )
        with np.load(path) as archive:
            np.testing.assert_array_equal(archive["density_uv_kHz_per_mm2"], hist)
        document = json.loads(sidecar_path(path).read_text())
        self.assertEqual(document["arrays"]["density_uv_kHz_per_mm2"], [2, 3])
        self.assertEqual(document["model_constants"]["drop_distance_m"], 0.45)
        self.assertEqual(document["input_files"][1], {"file": "gone.txt", "missing": True})
        self.assertEqual(list(self.root.glob(".*.tmp")), [])

    def test_manifest_preserves_analysis_order(self):
        manifest = file_manifest(self.inputs, ["shot_2.txt", "shot_1.txt"])
        self.assertEqual([entry["file"] for entry in manifest], ["shot_2.txt", "shot_1.txt"])


if __name__ == "__main__":
    unittest.main()
