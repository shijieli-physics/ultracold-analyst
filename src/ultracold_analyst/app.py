"""Desktop application for offline event analysis and modelling."""

import logging
import multiprocessing as mp
from pathlib import Path
import sys
import tempfile

from .analysis_models import DEFAULT_DROP_DISTANCE_M, DEFAULT_GRAVITY_M_S2
from .batch_processing import DEFAULT_MAX_WORKERS, set_max_workers
from .demo import BINS, DELTA, WINDOW, write_demo
from .gui_runtime import QtCore, QtGui, QtWidgets
from .gui_common import (APP_DIR, VERSION, MODULE_STATE_COLORS, _guard_wheel,
                         _guard_wheel_controls, _module_state_icon, _show_error)
from .gui_g2 import G2Tab
from .gui_xy import XYTab
from .gui_widgets import PathHistoryComboBox
from .gui_models import FFTab, ODTab
from .plot_style import apply_nature_style


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        # Figures take the window colour on screen and white when saved.
        apply_nature_style(self.palette().color(QtGui.QPalette.ColorRole.Window).name())
        self.setWindowTitle(VERSION)
        self.resize(1180, 820)
        self.setMinimumSize(900, 620)
        self.setAcceptDrops(True)

        self.shared_defaults = self._shared_defaults()
        self.g2_defaults = self._g2_defaults()
        self.xy_defaults = self._xy_defaults()
        self._demo_root = None

        central = QtWidgets.QWidget(); self.setCentralWidget(central)
        # Holds the initial keyboard focus, so the window does not open with a
        # focus ring on the data path (the least-used control).
        central.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
        root = QtWidgets.QVBoxLayout(central)
        root.setContentsMargins(8, 6, 8, 4)
        root.setSpacing(6)
        self.data_bar = QtWidgets.QWidget()
        path_row = QtWidgets.QHBoxLayout(self.data_bar)
        path_row.setContentsMargins(0, 0, 0, 0)
        self.path = PathHistoryComboBox(
            str(self.shared_defaults.get("data_path", "")),
            self.shared_defaults.get("path_history", ()),
        )
        self.suffix = QtWidgets.QComboBox()
        self.suffix.addItem("TXT", ".txt")
        self.suffix.addItem("NumPy", ".npy")
        self.suffix.setMaximumWidth(95)
        self.suffix.setToolTip("Supported input formats: text (.txt) and NumPy (.npy).")
        self.path_button = QtWidgets.QPushButton("Choose file/folder…")
        path_menu = QtWidgets.QMenu(self.path_button)
        path_menu.addAction("Choose file…", self.select_file)
        path_menu.addAction("Choose folder…", self.select_directory)
        self.path_button.setMenu(path_menu)
        path_row.addWidget(self.path, 1)
        path_row.addWidget(self.suffix)
        path_row.addWidget(self.path_button)
        self.path.setToolTip("Event file or folder for G2 and XY. You can also drop a folder onto the window.")

        self.rotation_label = QtWidgets.QLabel("Analysis θ")
        self.rotation_angle = QtWidgets.QDoubleSpinBox()
        self.rotation_angle.setRange(-180.0, 180.0)
        self.rotation_angle.setDecimals(3)
        self.rotation_angle.setSingleStep(0.1)
        self.rotation_angle.setSuffix("°")
        self.rotation_angle.setValue(float(self.shared_defaults.get("rotation_deg", 0.0)))
        self.rotation_angle.setToolTip(
            "Positive theta turns analysis axis u counter-clockwise from reconstructed x toward y."
        )
        saved_format = str(self.shared_defaults.get("data_format", "")).lower()
        if saved_format not in {".txt", ".npy"}:
            saved_format = (
                ".npy"
                if Path(self.path.text().strip()).suffix.lower() == ".npy"
                else ".txt"
            )
        self.suffix.setCurrentIndex(self.suffix.findData(saved_format))
        self.workers_label = QtWidgets.QLabel("Workers")
        self.workers = QtWidgets.QSpinBox()
        self.workers.setRange(1, max(1, mp.cpu_count()))
        self.workers.setValue(min(self.workers.maximum(), max(1, int(
            self.shared_defaults.get("max_workers", DEFAULT_MAX_WORKERS)
        ))))
        self.workers.setToolTip("Maximum worker processes for offline analysis")
        _guard_wheel(self.workers)
        self.workers.valueChanged.connect(set_max_workers)
        set_max_workers(self.workers.value())
        path_row.addSpacing(8)
        path_row.addWidget(self.rotation_label); path_row.addWidget(self.rotation_angle)
        status = self.statusBar()
        status.setSizeGripEnabled(True)
        status.addPermanentWidget(self.workers_label)
        status.addPermanentWidget(self.workers)
        self.demo_button = QtWidgets.QPushButton("Try example")
        self.demo_button.setToolTip("Replaces the current G2 and XY selection with synthetic events")
        menu = QtWidgets.QMenu(self.demo_button)
        menu.addAction("Paired arrival times", lambda: self.run_demo("paired"))
        menu.addAction("Shuffled control", lambda: self.run_demo("shuffled"))
        self.demo_button.setMenu(menu)
        path_row.addWidget(self.demo_button)
        self.show_status("Select one folder of shots or try a synthetic example.", 0)
        self.tabs = QtWidgets.QTabWidget(); root.addWidget(self.tabs, 1)
        self.g2 = G2Tab(self, self.g2_defaults)
        self.g2.header_slot.addWidget(self.data_bar)
        self.xy = XYTab(self, self.xy_defaults)
        self.od = ODTab(self, self._od_defaults())
        self.ff = FFTab(self, self._ff_defaults())
        self.module_widgets = dict(g2=self.g2, xy=self.xy, od=self.od, ff=self.ff)
        for tab, title in zip(self.module_widgets.values(),
                              ("G2Processor", "XYProcessor", "ODSimulator", "FFCalculator")):
            self.tabs.addTab(tab, title)
        self.tabs.setIconSize(QtCore.QSize(14, 14))
        self.module_states = {}
        self.module_details = {}
        self._submitted_parameters = {}
        self._processed_parameters = {}
        for module in self.module_widgets:
            self.set_module_state(module, "idle")
        self.rotation_angle.valueChanged.connect(self._rotation_changed)
        self.path.currentTextChanged.connect(self._shared_inputs_changed)
        self.suffix.currentIndexChanged.connect(self._shared_inputs_changed)
        for module in ("g2", "xy"):
            tab = self.module_widgets[module]
            for key in self._selection_keys(module):
                tab.fields[key].textChanged.connect(
                    lambda _text, name=module: self._inputs_changed(name)
                )
        self.tabs.currentChanged.connect(self.xy._draw_selected_page)
        self.tabs.currentChanged.connect(self._page_changed)
        self._sync_text_input_controls()
        self._install_shortcuts()
        self._connect_return_keys()
        _guard_wheel_controls(self)
        self._page_changed(self.tabs.currentIndex())
        central.setFocus()

    def _page_changed(self, _index):
        # One shared data bar, moved into whichever of G2/XY is shown: it sits
        # under the tab bar, so switching pages never shifts the tabs.
        page = self.tabs.currentWidget()
        if page in (self.g2, self.xy):
            if self.data_bar.parentWidget() is not page:
                page.header_slot.addWidget(self.data_bar)
            self.data_bar.show()
        else:
            self.data_bar.hide()

    def run_demo(self, name):
        if self.g2.batch_running or self.xy.batch_running or self.xy.fits_running:
            self.show_status("Wait for the current analysis to finish.")
            return
        try:
            if self._demo_root is None:
                directory = QtWidgets.QFileDialog.getExistingDirectory(
                    self, "Choose where to keep the synthetic example (~5 MB)", str(Path.home()))
                if not directory:
                    return
                root = Path(tempfile.mkdtemp(prefix="uca-demo-", dir=directory)) / "events"
                write_demo(root)
                self._demo_root = root
            self._use_data_path(self._demo_root / name)
            self.rotation_angle.setValue(0)
            for tab in (self.g2, self.xy):
                for axis in "txy":
                    for key, value in zip(("min", "max"), WINDOW[f"{axis}_range"]):
                        tab.fields[f"{axis}_{key}"].setText(str(value))
            for key, value in dict(delta_t=DELTA[0], delta_x=DELTA[1], delta_y=DELTA[2],
                                   dim=0, bins=BINS, k=1, cutoff=0).items():
                self.g2.fields[key].setText(str(value))
            for key, value in dict(bin_t=100, bin_x=30, bin_y=30, trig=0).items():
                self.xy.fields[key].setText(str(value))
            self.tabs.setCurrentWidget(self.g2)
            self.show_status(f"Synthetic {name} data. Use XYProcessor to inspect the same shots.", 0)
            self.g2.process()
        except Exception as exc:
            _show_error(self, "Example error", exc)

    def _install_shortcuts(self):
        actions = self.menuBar().addMenu("Analysis")
        for label, shortcut, action in [
            ("Choose folder…", "Ctrl+O", self.select_directory),
            ("Run", "Ctrl+R", lambda: (self.g2.process, self.xy.process, self.od.simulate,
                                      self.ff.calculate)[self.tabs.currentIndex()]()),
            ("Export event analysis…", "Ctrl+E", self.export_current),
            ("Cancel event analysis", "Esc", self.cancel_current),
            ("Module help", "F1", lambda: self.tabs.currentWidget().show_help()),
        ]:
            item = actions.addAction(label)
            item.setShortcut(QtGui.QKeySequence(shortcut))
            item.triggered.connect(action)

    def export_current(self):
        tab = self.tabs.currentWidget()
        if tab in (self.g2, self.xy):
            tab.export_data()
        else:
            self.show_status("Data export is available in G2Processor and XYProcessor.")

    def cancel_current(self):
        tab = self.tabs.currentWidget()
        if tab in (self.g2, self.xy) and tab.batch_running:
            tab.cancel_batch()

    def closeEvent(self, event):
        if self.xy.fits_running or any(t.batch_running for t in (self.g2, self.xy, self.od)):
            self.show_status("Wait for calculations to finish or cancel the active event analysis.")
            event.ignore()
            return
        super().closeEvent(event)

    def show_status(self, message, timeout_ms=8000):
        """Non-blocking message in the status bar."""
        self.statusBar().showMessage(str(message), timeout_ms)

    def _connect_return_keys(self):
        """Enter in a parameter field runs the calculation that field belongs to."""

        xy_fits = {"T_tof_uK": "fit_tof", "T_uv_uK": "show_realcloud"}
        for key in ("A", "mean", "sigma", "offset", "cutmin", "cutmax"):
            xy_fits[f"{key}_x"] = "fit_x"
            xy_fits[f"{key}_y"] = "fit_y"
        routes = (
            (self.g2, {key: "fit" for key in ("A", "sigma", "offset")}, "process"),
            (self.xy, xy_fits, "process"),
            (self.od, {}, "simulate"),
            (self.ff, {}, "calculate"),
        )
        for tab, specific, default in routes:
            for key, field in tab.fields.items():
                if isinstance(field, QtWidgets.QLineEdit) and key not in ("drop_distance_m", "gravity_m_s2"):
                    name = specific.get(key, default)
                    # Look the method up when Enter is pressed, not when connecting.
                    field.returnPressed.connect(lambda tab=tab, name=name: getattr(tab, name)())

    def _use_data_path(self, path):
        """Select an event file or folder, choosing the format when it is unambiguous."""

        path = Path(path)
        if path.is_file():
            index = self.suffix.findData(path.suffix.lower())
            if index < 0:
                self.show_status("Only .txt and .npy event files are supported")
                return False
            self.suffix.setCurrentIndex(index)
        elif path.is_dir():
            suffixes = {
                item.suffix.lower() for item in path.iterdir()
                if item.is_file() and item.suffix.lower() in (".txt", ".npy")
            }
            if len(suffixes) == 1:
                # A folder with only one event format selects that format.
                self.suffix.setCurrentIndex(self.suffix.findData(suffixes.pop()))
        else:
            return False
        self.path.setText(str(path))
        return True

    def dragEnterEvent(self, event):
        urls = event.mimeData().urls() if event.mimeData().hasUrls() else []
        if len(urls) == 1 and urls[0].isLocalFile():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        path = event.mimeData().urls()[0].toLocalFile()
        if self._use_data_path(path):
            if self.tabs.currentWidget() not in (self.g2, self.xy):
                self.tabs.setCurrentWidget(self.xy)
            self.show_status(f"Data source: {path}")
            event.acceptProposedAction()

    @staticmethod
    def _selection_keys(module):
        if module == "g2":
            return ("delta_t", "delta_x", "delta_y", "bins", "t_min", "t_max",
                    "x_min", "x_max", "y_min", "y_max", "cutoff", "dim", "k", "order", "deli")
        return ("t_min", "t_max", "x_min", "x_max", "y_min", "y_max",
                "bin_t", "bin_x", "bin_y", "trig", "order", "delimiter")

    def _analysis_parameters(self, module):
        values = {"path": self.path.text().strip(), "format": self.data_suffix(),
                  "rotation_deg": self.rotation_deg()}
        for key in self._selection_keys(module):
            if self.data_suffix() == ".npy" and key in ("order", "deli", "delimiter"):
                continue
            value = self.module_widgets[module].fields[key].text().strip()
            try:
                value = float(value)
            except ValueError:
                pass
            values[key] = value
        return values

    def result_parameters(self, module):
        """Use only the completed calculation for exports, even during a new run."""
        return dict(self._processed_parameters.get(module, {}))

    def _sync_text_input_controls(self):
        enabled = self.data_suffix() == ".txt"
        for tab, delimiter in ((self.g2, "deli"), (self.xy, "delimiter")):
            for key in ("order", delimiter):
                tab.fields[key].setEnabled(enabled)
                tab.fields[key].setToolTip(
                    "Used for TXT input." if enabled else "NumPy files already contain canonical (t, x, y) columns."
                )

    def _shared_inputs_changed(self, *_args):
        self._sync_text_input_controls()
        for module in ("g2", "xy"):
            self._inputs_changed(module)

    def _inputs_changed(self, module):
        parameters = self._submitted_parameters.get(module) or self.result_parameters(module)
        if not parameters:
            tab = self.module_widgets[module]
            if (module == "g2" and tab.x is not None) or (module == "xy" and hasattr(tab, "hist_2d")):
                text = "Selection changed — reload to update the result"
                tab.result_status.setText(text)
                tab.mark_stale(True)
                self.set_module_state(module, "idle", text)
            return
        changed = parameters != self._analysis_parameters(module)
        tab = self.module_widgets[module]
        if tab.batch_running:
            text = "Calculating earlier selection; inputs changed" if changed else "Calculating selected data"
            self._show_result_status(tab, parameters, text)
        else:
            text = self._show_result_status(tab, parameters, None, changed)
            self.set_module_state(module, "idle" if changed else "complete", text)
        tab.mark_stale(changed)

    def _show_result_status(self, tab, parameters, text, changed=False):
        """Status line and parameter tooltip of a G2/XY result; returns the text."""

        if text is None:
            source = self._source_label(parameters["path"], getattr(tab, "result_file_count", None))
            text = ("Parameters changed — reload to update the result" if changed
                    else f"Result: {source} · θ={parameters['rotation_deg']:g}°")
        tab.result_status.setText(text)
        tab.result_status.setToolTip("Parameters used by this result:\n" + "\n".join(
            f"{key}: {value}" for key, value in parameters.items()
        ))
        return text

    @staticmethod
    def _source_label(path, file_count=None):
        path = Path(str(path))
        parts = [part for part in (path.parent.name, path.name) if part]
        label = "/".join(parts) or str(path)
        if file_count:
            label += f" · {file_count} shot{'s' if file_count != 1 else ''}"
        return label

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QtCore.QEvent.Type.WindowStateChange and hasattr(self, "xy"):
            QtCore.QTimer.singleShot(0, lambda: self.xy._draw_selected_page(0))

    def data_path(self):
        path = self.path.text().strip()
        if path:
            self.path.remember(path)
        return path
    def data_suffix(self): return str(self.suffix.currentData())
    def rotation_deg(self): return float(self.rotation_angle.value())

    def _rotation_changed(self):
        self._shared_inputs_changed()

    def set_module_state(self, module, state, detail=None):
        if module not in self.module_widgets:
            raise KeyError(f"Unknown module state target: {module}")
        if state not in MODULE_STATE_COLORS:
            raise ValueError(f"Unknown module state: {state}")
        self.module_states[module] = state
        self.module_details[module] = detail
        descriptions = {
            "idle": "Idle",
            "running": "Operation running",
            "complete": "Last operation completed",
            "error": "Last operation failed",
        }
        tooltip = descriptions[state]
        if detail:
            tooltip = f"{tooltip}: {detail}"
        index = self.tabs.indexOf(self.module_widgets[module])
        self.tabs.setTabIcon(index, _module_state_icon(state))
        self.tabs.setTabToolTip(index, tooltip)

    def set_running(self, module):
        if module in ("g2", "xy"):
            self._submitted_parameters[module] = self._analysis_parameters(module)
        self.set_module_state(module, "running")

    def set_complete(self, module):
        self.set_module_state(module, "complete")
        if module in ("g2", "xy"):
            self._processed_parameters[module] = self._submitted_parameters.pop(
                module, self._analysis_parameters(module),
            )
            # The callback runs before the worker reference is cleared. Compare
            # the saved request directly so edits made during processing remain visible.
            parameters = self._processed_parameters[module]
            changed = parameters != self._analysis_parameters(module)
            text = self._show_result_status(self.module_widgets[module], parameters, None, changed)
            self.set_module_state(module, "idle" if changed else "complete", text)
            # A fresh result clears the outdated marks of the previous one.
            self.module_widgets[module].mark_stale(changed)

    def set_idle(self, module, *, error=False):
        self._submitted_parameters.pop(module, None)
        if module in self._processed_parameters:
            self._inputs_changed(module)
        self.set_module_state(module, "error" if error else "idle")

    def select_file(self):
        current = Path(self.path.text().strip()).expanduser()
        start = current.parent if current.is_file() else current
        filename, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Choose event-data file", str(start if start.exists() else APP_DIR),
            "Event data (*.txt *.npy);;Text data (*.txt);;NumPy data (*.npy)",
        )
        if filename and not self._use_data_path(filename):
            _show_error(
                self, "Unsupported event-data file",
                ValueError("Only .txt and .npy event-data files are supported."),
            )

    def select_directory(self):
        current = Path(self.path.text().strip()).expanduser()
        start = current.parent if current.is_file() else current
        directory = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose event-data folder", str(start if start.exists() else APP_DIR),
        )
        if directory:
            self._use_data_path(directory)

    @staticmethod
    def _shared_defaults():
        return {
            "data_path": "", "path_history": [], "data_format": ".txt",
            "rotation_deg": 0.0, "max_workers": DEFAULT_MAX_WORKERS,
        }

    @staticmethod
    def _g2_defaults():
        return {"delta_t": .001, "delta_x": .0005, "delta_y": .0005, "bins": 30, "t_min": .25, "t_max": .35,
                "k": 1, "cutoff": 1e-6, "dim": 0, "order": "txy", "A": 1, "sigma": .0001,
                "offset": 1, "deli": ",", "x_min": -.04, "x_max": .04, "y_min": -.04, "y_max": .04}

    @staticmethod
    def _xy_defaults():
        return {"t_min": .25, "t_max": .35, "x_min": -.03, "x_max": .03, "y_min": -.03, "y_max": .03,
                "bin_t": 500, "bin_x": 500, "bin_y": 500, "order": "txy", "delimiter": ",", "tof": .300,
                "A_x": 10, "mean_x": 0, "sigma_x": .02, "offset_x": 0, "cutmin_x": 0, "cutmax_x": 0,
                "A_y": 10, "mean_y": 0, "sigma_y": .02, "offset_y": 0, "cutmin_y": 0, "cutmax_y": 0,
                "T_tof_uK": 1.0, "T_uv_uK": 200, "trig": 0,
                "drop_distance_m": DEFAULT_DROP_DISTANCE_M, "gravity_m_s2": DEFAULT_GRAVITY_M_S2}

    @staticmethod
    def _od_defaults():
        return {"beam1_V": 1.0, "beam2_V": 1.0, "k1": 1.0, "k2": 1.0,
                "beam1_w0": 60e-6, "beam2_w0": 50e-6,
                "cross_angle": 90, "fit_half_width_um": 10,
                "beam2_dx_um": 0, "beam2_dy_um": 0, "beam2_dz_um": 0,
                "x_waist_multiples": 4, "y_waist_multiples": 4,
                "z_waist_multiples": 4, "surface_plane": "xy"}

    @staticmethod
    def _ff_defaults():
        return {"fx": 1000, "fy": 1200, "fz": 1500, "Temperature": 10e-6, "Counts": 100, "TOF": .300,
                "dx": 100, "dy": 100, "quantum_efficiency": 1.0}


def main():
    mp.freeze_support()
    # Processing modules report durations, worker counts and fallbacks through
    # logging; show them on the terminal that launched the GUI.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s")
    QtWidgets.QApplication.setHighDpiScaleFactorRoundingPolicy(
        QtCore.Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName(VERSION)
    # The plots, colour maps and publication exports are designed for a light
    # background; a dark window around white figures is harder to read.
    hints = app.styleHints()
    if hasattr(hints, "setColorScheme"):
        hints.setColorScheme(QtCore.Qt.ColorScheme.Light)
    window = MainWindow()
    window.show()
    return app.exec()

if __name__ == "__main__":
    raise SystemExit(main())
