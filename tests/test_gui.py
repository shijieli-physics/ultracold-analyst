"""Exercise the installed desktop application without a physical display."""
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from ultracold_analyst.app import MainWindow, QtWidgets
from ultracold_analyst.gui_help import OD_HELP_HTML, FF_HELP_HTML, G2_HELP_HTML, XY_HELP_HTML, HelpDialog


class DesktopTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def wait_for(self, tab):
        until = time.monotonic() + 30
        while tab.batch_running or getattr(tab, "fits_running", False):
            self.app.processEvents()
            self.assertLess(time.monotonic(), until)
            time.sleep(.005)
        self.app.processEvents()

    def test_help_equations(self):
        for content in (OD_HELP_HTML, FF_HELP_HTML, G2_HELP_HTML, XY_HELP_HTML):
            dialog = HelpDialog("Help", content)
            self.assertIn("<img", dialog.browser.toHtml())
            dialog.close()

    def test_offline_workflow(self):
        errors = []
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            QtWidgets.QMessageBox, "critical", side_effect=lambda *args: errors.append(str(args[2]))
        ), patch.object(QtWidgets.QFileDialog, "getExistingDirectory", return_value=tmp):
            window = MainWindow()
            self.addCleanup(window.close)
            window.show()
            self.app.processEvents()
            self.assertIn("Shijie Li, Yash Wath", OD_HELP_HTML)
            self.assertEqual(window.tabs.count(), 4)
            window.run_demo("paired")
            self.wait_for(window.g2)
            self.assertFalse(errors, errors)
            self.assertAlmostEqual(window.g2.g2[0], 1.1927, places=4)
            output = Path(tmp) / "example.csv"
            with patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(output), "")):
                window.g2.export_data()
            self.assertFalse(errors, errors)
            self.assertTrue(output.exists())
            self.assertEqual(len(json.loads(output.with_suffix(".provenance.json").read_text())["input_files"]), 200)
            window.run_demo("shuffled")
            self.wait_for(window.g2)
            self.assertFalse(errors, errors)
            self.assertAlmostEqual(window.g2.g2[0], .9992, places=4)
            window.tabs.setCurrentWidget(window.xy)
            window.xy.process()
            self.wait_for(window.xy)
            self.assertFalse(errors, errors)
            self.assertAlmostEqual(window.xy.counts, 500.)
            window._use_data_path(str(window._demo_root / "paired" / "shot_000.npy"))
            window.xy.process()
            self.wait_for(window.xy)
            output = Path(tmp) / "single.npz"
            with patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(output), "")):
                window.xy.export_data()
            self.assertFalse(errors, errors)
            record = json.loads(output.with_suffix(".provenance.json").read_text())
            self.assertTrue(record["input_files"][0]["sha256"])
            window.tabs.setCurrentWidget(window.od)
            window.od.simulate()
            self.wait_for(window.od)
            self.assertFalse(errors, errors)
            self.assertEqual(window.module_states["od"], "complete")
            window.tabs.setCurrentWidget(window.ff)
            window.ff.use_od_frequencies()
            window.ff.calculate()
            self.assertFalse(errors, errors)
            self.assertEqual(window.module_states["ff"], "complete")
            window.close()
