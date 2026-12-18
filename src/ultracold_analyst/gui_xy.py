"""Xy interface components."""

from __future__ import annotations

from .gui_runtime import QtCore, QtWidgets, np, plt
from .analysis_models import (
    HELIUM4_MASS_KG, summarize_fit,
    arrival_time_density, fit_arrival_time, fit_spatial_gaussian, gaussian_full,
    temperature_from_spatial_sigma_K, temperature_from_velocity_width_K, thermal_cloud_2d,
    thermal_mcp_extrapolation,
)
from .gui_common import (
    UnitEntry, _button_grid, _compact_grid, _entry, _field_grid, _secondary_label, _section_label,
    _set_stale_style, _shortcut_text, _show_error, _sidebar_layout, _style_sub_tabs, _text_input_fields,
)
from .gui_help import HelpDialog, XY_HELP_HTML
from .gui_widgets import (
    BatchProgressPanel, CollapsiblePanel, FigureWindow, PlotPanel, PointCloudWindow, ResultsPanel,
)
from .provenance import export_xy
from pathlib import Path
from .batch_processing import ProcessingCancelled
from .gui_workers import AsyncBatchMixin, CalculationQueue
from .plot_style import (
    DENSITY_CMAP, DOUBLE_COLUMN_IN, PALETTE, SINGLE_COLUMN_IN, add_note, bin_centers, density_norm, format_value_uncertainty, style_axes,
)
from .txy692 import XYProcessor_t
import os

# On-screen plot units: arrival time in ms, u/v in mm. Arrays, fits, settings
# and exports stay in SI; only the plotted coordinates are scaled.
T_SCALE = 1e3
UV_SCALE = 1e3
# Histograms are drawn as steps: a line through bin centres would suggest
# values between bins that were never measured.
HISTOGRAM_STYLE = dict(drawstyle="steps-mid", linewidth=1.2, markeredgewidth=0)
# Fields a fit reads besides its profile. Editing one after a fit marks that
# fit outdated without touching the histograms (initial guesses only seed
# the optimiser and are not listed).
# Fit legends sit in the empty upper-right corner of a centred profile;
# "best" could land on the curves in small panels.
FIT_LEGEND_LOC = "upper right"
FIT_INPUT_KEYS = {
    "tof": ("drop_distance_m", "gravity_m_s2"),
    "x": ("tof", "cutmin_x", "cutmax_x"),
    "y": ("tof", "cutmin_y", "cutmax_y"),
}
FIT_INPUT_LABELS = {
    "drop_distance_m": "drop distance", "gravity_m_s2": "g", "tof": "TOF",
    "cutmin_x": "u exclusion", "cutmax_x": "u exclusion",
    "cutmin_y": "v exclusion", "cutmax_y": "v exclusion",
}


class XYTab(QtWidgets.QWidget, AsyncBatchMixin):
    def __init__(self, main, defaults):
        super().__init__()
        self.main = main
        self.defaults = defaults
        self.windows = []
        self.analysis_directory = self.main.data_path()
        self.analysis_source_file = ""
        self.fit_queue = CalculationQueue(self)
        self._fit_state = {"results": {}, "requests": {}, "source": ""}
        self._defer_integrated_refresh = False
        self._dirty_plot_panels = set()
        self.fit_line_tof = self.fit_line_x = self.fit_line_y = None
        self.realcloud_line_x = self.realcloud_line_y = None
        self.fitted_tof_temperature_K = None
        self.point_cloud_window = None
        self._init_async_batch()

        sidebar, main_area = _sidebar_layout(self)
        self.fields = {}
        self.auto_guess = {}
        self._selectors = {}

        sidebar.addWidget(_section_label("Selection"))
        self.selection_panel = _field_grid(self.fields, defaults, [
            (("t_min", "t min", "ms"), ("t_max", "t max", "ms")),
            (("x_min", "u min", "mm"), ("x_max", "u max", "mm")),
            (("y_min", "v min", "mm"), ("y_max", "v max", "mm")),
            (("bin_t", "Bins t", None), ("bin_x", "Bins u", None)),
            (("bin_y", "Bins v", None), ("trig", "trig", None)),
            (("tof", "TOF", "ms"),),
        ], default=0, integer=("bin_t", "bin_x", "bin_y"))
        sidebar.addWidget(self.selection_panel)

        self.load_button = QtWidgets.QPushButton("Load and Plot")
        self.load_button.setDefault(True)
        self.load_button.setToolTip(f"Recalculate with the current selection (Enter or {_shortcut_text('Ctrl+R')})")
        self.load_button.clicked.connect(self.process)
        sidebar.addWidget(self.load_button)
        self.batch_progress = BatchProgressPanel(self.cancel_batch)
        sidebar.addWidget(self.batch_progress)
        self.result_status = QtWidgets.QLabel("No processed result")
        self.result_status.setWordWrap(True)
        sidebar.addWidget(self.result_status)
        self.results_panel = ResultsPanel("Results", "Counts and fitted temperatures appear here.")
        sidebar.addWidget(self.results_panel)
        self._result_values = {}

        self.show_3d_button = QtWidgets.QPushButton("Show 3D Plot")
        self.show_3d_button.clicked.connect(self.show_3d)
        self.export_button = QtWidgets.QPushButton("Export data…")
        self.export_button.setToolTip(f"Save the displayed histograms as NPZ with a provenance record ({_shortcut_text('Ctrl+E')})")
        self.export_button.clicked.connect(self.export_data)
        help_button = QtWidgets.QPushButton("Help")
        help_button.clicked.connect(self.show_help)
        sidebar.addWidget(_button_grid([self.show_3d_button, self.export_button, help_button]))

        cloud = QtWidgets.QWidget()
        cloud_grid = QtWidgets.QGridLayout(cloud)
        cloud_grid.setContentsMargins(0, 0, 0, 0)
        transverse_label = QtWidgets.QLabel("Tuv assumption (µK)")
        transverse_label.setToolTip(
            "Assumed transverse u-v temperature used only by the Real Cloud model. "
            "It is independent of the arrival-time temperature."
        )
        transverse_temperature = QtWidgets.QLineEdit(str(defaults.get("T_uv_uK", 200)))
        transverse_temperature.setMaximumWidth(80)
        transverse_temperature.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        transverse_temperature.setToolTip(transverse_label.toolTip())
        self.fields["T_uv_uK"] = transverse_temperature
        realcloud_button = QtWidgets.QPushButton("Show Real Cloud")
        realcloud_button.clicked.connect(self.show_realcloud)
        cloud_grid.addWidget(transverse_label, 0, 0)
        cloud_grid.addWidget(transverse_temperature, 0, 1)
        cloud_grid.addWidget(realcloud_button, 1, 0, 1, 2)
        self.realcloud_panel = CollapsiblePanel("Real cloud model", cloud)
        sidebar.addWidget(self.realcloud_panel)

        model = _field_grid(self.fields, defaults, [
            (("drop_distance_m", "Drop distance (m)", None),), (("gravity_m_s2", "g (m/s²)", None),),
        ])
        model.setToolTip(
            "Fixed constants of the arrival-time model: distance from the trap to the MCP "
            "and local gravitational acceleration. They are stored with fits and exports."
        )
        self.model_panel = CollapsiblePanel("Arrival-time model constants", model)
        sidebar.addWidget(self.model_panel)
        self.advanced_panel = CollapsiblePanel(
            "Advanced text input", _text_input_fields(self.fields, defaults, "delimiter"),
        )
        sidebar.addWidget(self.advanced_panel)

        self.fit_queue_status = QtWidgets.QLabel()
        self.fit_queue_status.setWordWrap(True)
        self.fit_queue_status.hide()
        sidebar.addWidget(self.fit_queue_status)
        self.fit_queue.changed.connect(self._refresh_fit_queue_status)
        self.fit_queue_timer = QtCore.QTimer(self)
        self.fit_queue_timer.setInterval(500)
        self.fit_queue_timer.timeout.connect(self._refresh_fit_queue_status)
        self.fit_status = QtWidgets.QLabel("")
        self.fit_status.setWordWrap(True)
        self.fit_status.hide()
        sidebar.addWidget(self.fit_status)
        sidebar.addStretch(1)

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setDocumentMode(True)
        _style_sub_tabs(self.tabs)
        main_area.addWidget(self.tabs, 1)
        self._create_2d_page()
        self._create_tof_page()
        self._create_uv_page("x")
        self._create_uv_page("y")
        self._create_integrated_page()
        self.tabs.currentChanged.connect(self._draw_selected_page)
        for kind in ("x", "y"):
            for key in ("cutmin", "cutmax"):
                self.fields[f"{key}_{kind}"].textChanged.connect(
                    lambda _text, kind=kind: self._update_cut_span(kind))
        self._selection_stale = False
        for key in sorted({key for keys in FIT_INPUT_KEYS.values() for key in keys}):
            self.fields[key].textChanged.connect(lambda _text: self._apply_staleness())

    def mark_stale(self, stale):
        """Highlight that the displayed result no longer matches the inputs."""

        _set_stale_style(self.result_status, stale)
        self._selection_stale = bool(stale)
        self._apply_staleness()

    def _plot_panels(self):
        return (self.plot2d, self.plot_tof, self.plot_x, self.plot_y, self.plot_integrated)

    def _fit_input_values(self, kind):
        values = {}
        for key in FIT_INPUT_KEYS[kind]:
            text = self.fields[key].text().strip()
            try:
                values[key] = float(text)
            except ValueError:
                values[key] = text
        return values

    def outdated_fits(self):
        """``{kind: changed input keys}`` for displayed fits whose inputs were edited since.

        The histograms do not depend on these inputs, only the fitted
        temperatures (TOF, drop distance, g) and widths (exclusion interval) do.
        """

        state = getattr(self, "_fit_state", None) or {}
        used = state.get("inputs", {})
        outdated = {}
        for kind, outcome in state.get("results", {}).items():
            if outcome[1] is not None or kind not in used:
                continue
            current = self._fit_input_values(kind)
            changed = tuple(key for key in FIT_INPUT_KEYS[kind] if current[key] != used[kind].get(key))
            if changed:
                outdated[kind] = changed
        return outdated

    def _apply_staleness(self):
        """Grey out what no longer matches the inputs: everything, or single fits."""

        if not hasattr(self, "plot_integrated"):
            return
        if self._selection_stale:
            note = "The selection changed after this result; load again to update."
            self.results_panel.set_stale(True, note)
            for panel in self._plot_panels():
                panel.set_stale(True, "Outdated: selection changed · Load and Plot to update")
            return
        outdated = self.outdated_fits()
        rows = set()
        for kind, keys in outdated.items():
            if kind == "tof":
                rows.add("T (arrival time)")
                continue
            label = "u" if kind == "x" else "v"
            rows.add(f"T {label}")
            if any(key.startswith("cut") for key in keys):
                rows.add(f"σ {label}")
        names = sorted({FIT_INPUT_LABELS[key] for keys in outdated.values() for key in keys})
        changed = ", ".join(names)
        self.results_panel.set_stale(
            rows, f"{changed} changed after these fits; press Fit again to update." if rows else "",
        )
        for kind, panel in (("tof", self.plot_tof), ("x", self.plot_x), ("y", self.plot_y)):
            keys = outdated.get(kind, ())
            panel.set_stale(bool(keys), "Outdated fit: " + ", ".join(
                sorted({FIT_INPUT_LABELS[key] for key in keys})) + " changed · Fit again")
        self.plot_integrated.set_stale(bool(outdated), f"Outdated fit: {changed} changed · Fit again")
        self.plot2d.set_stale(False)

    def _page(self, name):
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        self.tabs.addTab(page, name)
        return page, layout

    def _create_2d_page(self):
        page, layout = self._page("2D")
        controls = QtWidgets.QHBoxLayout()
        controls.setContentsMargins(0, 2, 0, 2)
        controls.addStretch(1)
        self.display_mode = QtWidgets.QComboBox()
        for name, value in (("linear", 1), ("log", 2), ("sqrt", 3)):
            self.display_mode.addItem(name, value)
        hint = _secondary_label("Drag a rectangle on the u-v map to set the u/v range.")
        hint.setWordWrap(False)
        controls.addWidget(hint)
        controls.addSpacing(16)
        controls.addWidget(QtWidgets.QLabel("Colour scale"))
        controls.addWidget(self.display_mode)
        # Display-only option: redraw at once, without recalculating.
        self.display_mode.setToolTip("Colour scale of the density maps; applied immediately.")
        self.display_mode.currentIndexChanged.connect(self._display_mode_changed)
        controls.addStretch(1)
        layout.addLayout(controls)
        self.plot2d = PlotPanel(page)
        layout.addWidget(self.plot2d, 1)

    def _display_mode_changed(self, _index):
        if hasattr(self, "hist_2d"):
            self.replot_2d_views()

    def replot_2d_views(self):
        self.plot_2d()
        if hasattr(self, "hist_2d"):
            self._refresh_integrated()

    def _fit_controls(self, layout, definitions, callback, *, auto_key=None, hint=""):
        group = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(group)
        _compact_grid(group, grid)
        grid.setContentsMargins(0, 2, 0, 2)
        grid.setHorizontalSpacing(5)
        for index, (key, label, unit) in enumerate(definitions):
            row, column = divmod(index, 3)
            self.fields[key] = _entry(grid, label, self.defaults.get(key, 0), row, column, width=80, unit=unit)
        button = QtWidgets.QPushButton("Fit")
        button.setFixedWidth(54)
        button.clicked.connect(callback)
        grid.addWidget(button, 0, min(3, len(definitions)) * 2, max(1, (len(definitions) + 2) // 3), 1)
        if auto_key is not None:
            kind = auto_key[-1]
            checkbox = QtWidgets.QCheckBox("Auto initial values")
            checkbox.setToolTip(
                "Estimate A, mean, sigma and offset from the profile. Uncheck to use the values entered here."
            )
            checkbox.setChecked(bool(self.defaults.get(auto_key, True)))
            checkbox.toggled.connect(lambda checked, kind=kind: self._auto_guess_toggled(kind, checked))
            self.auto_guess[kind] = checkbox
            grid.addWidget(checkbox, 2, 0, 1, 4)
            self._auto_guess_toggled(kind, checkbox.isChecked())
        if hint:
            grid.addWidget(_secondary_label(hint), 2 if auto_key is None else 3, 0, 1, 7)
        layout.addWidget(group, 0, QtCore.Qt.AlignmentFlag.AlignHCenter)

    def _install_selector(self, kind, axis):
        """Mouse selection on a plot fills the matching fields; it never recalculates."""

        from matplotlib.widgets import RectangleSelector, SpanSelector

        props = dict(facecolor=PALETTE["blue"], edgecolor=PALETTE["blue"], alpha=0.18)
        low, high = axis.get_xlim()
        if kind == "uv":
            y_low, y_high = axis.get_ylim()
            # Navy at 18 % vanished on the dark magma map: a white dashed
            # outline over a faint white veil reads on every density.
            uv_props = dict(facecolor=(1.0, 1.0, 1.0, 0.10), edgecolor=(1.0, 1.0, 1.0, 0.95),
                            linewidth=1.2, linestyle="--")
            self._selectors[kind] = RectangleSelector(
                axis, lambda press, release: self.apply_uv_selection(
                    press.xdata, release.xdata, press.ydata, release.ydata),
                useblit=False, button=[1], props=uv_props,
                minspanx=abs(high - low) * 0.01, minspany=abs(y_high - y_low) * 0.01,
            )
            return
        callback = (self.apply_t_selection if kind == "tof"
                    else lambda start, stop, kind=kind: self.apply_cut_selection(kind, start, stop))
        self._selectors[kind] = SpanSelector(
            axis, callback, "horizontal", useblit=False, button=[1], props=props,
            minspan=abs(high - low) * 0.01,
        )

    def _set_range_fields(self, keys, values, message):
        """Fill fields from a plot selection given in the plotted (display) units."""

        for key, value in zip(keys, sorted(float(v) for v in values)):
            field = self.fields[key]
            if isinstance(field, UnitEntry):
                field.set_display_value(value)
            else:
                field.setText(f"{value:.6g}")
        self.main.show_status(message)
        return True

    def apply_uv_selection(self, u0, u1, v0, v1):
        """u/v rectangle in mm, as drawn on the map."""

        return (self._set_range_fields(("x_min", "x_max"), (u0, u1), "")
                and self._set_range_fields(("y_min", "y_max"), (v0, v1),
                                           "u/v range set from the map; press Enter or Load and Plot to apply"))

    def apply_t_selection(self, t0, t1):
        """Arrival-time span in ms, as drawn on the TOF plot."""
        return self._set_range_fields(("t_min", "t_max"), (t0, t1),
                                      "t range set from the TOF plot; press Enter or Load and Plot to apply")

    def apply_cut_selection(self, kind, start, stop):
        axis = "u" if kind == "x" else "v"
        return self._set_range_fields((f"cutmin_{kind}", f"cutmax_{kind}"), (start, stop),
                                      f"{axis} fit exclusion interval set; press Fit to apply")

    def _auto_guess_toggled(self, kind, automatic):
        for key in ("A", "mean", "sigma", "offset"):
            self.fields[f"{key}_{kind}"].setEnabled(not automatic)

    def _create_tof_page(self):
        page, layout = self._page("TOF")
        self._fit_controls(layout, (("T_tof_uK", "Temperature guess (µK)", None),), self.fit_tof,
                           hint="Drag across the plot to set the t range.")
        self.plot_tof = PlotPanel(page)
        layout.addWidget(self.plot_tof, 1)

    def _create_uv_page(self, kind):
        """The u (``kind="x"``) or v (``kind="y"``) marginal page with its Gaussian fit."""

        page, layout = self._page("U" if kind == "x" else "V")
        self._fit_controls(layout, tuple((f"{key}_{kind}", label, unit) for key, label, unit in (
            ("A", "A", None), ("mean", "mean", "mm"), ("sigma", "sigma", "mm"),
            ("offset", "offset", None), ("cutmin", "cut min", "mm"), ("cutmax", "cut max", "mm"),
        )), getattr(self, f"fit_{kind}"),
            auto_key=f"auto_p0_{kind}", hint="Drag across the plot to set the excluded cut interval.")
        panel = PlotPanel(page)
        setattr(self, f"plot_{kind}", panel)
        layout.addWidget(panel, 1)

    def _create_integrated_page(self):
        page, layout = self._page("Integrated")
        self.plot_integrated = PlotPanel(page)
        layout.addWidget(self.plot_integrated, 1)

    def showEvent(self, event):
        super().showEvent(event)
        QtCore.QTimer.singleShot(0, lambda: self._draw_selected_page(0))

    def _current_plot_panel(self):
        if not self.isVisible() or self.window().isMinimized():
            return None
        page = self.tabs.currentWidget()
        for panel in (
            self.plot2d, self.plot_tof, self.plot_x, self.plot_y,
            self.plot_integrated,
        ):
            if panel.parentWidget() is page:
                return panel
        return None

    def _set_plot_figure(self, panel, figure, *, name, freeze_layout=False):
        draw = panel is self._current_plot_panel()
        panel.set_figure(
            figure, name=name, directory=self.analysis_directory,
            draw=draw, freeze_layout=freeze_layout,
        )
        if draw:
            self._dirty_plot_panels.discard(panel)
        else:
            self._dirty_plot_panels.add(panel)

    def _request_panel_draw(self, panel):
        if panel is self._current_plot_panel():
            self._dirty_plot_panels.discard(panel)
            if panel.canvas is not None:
                panel.canvas.draw_idle()
        else:
            self._dirty_plot_panels.add(panel)

    @QtCore.Slot(int)
    def _draw_selected_page(self, _index):
        panel = self._current_plot_panel()
        self.plot_integrated.setMinimumHeight(420 if panel is self.plot_integrated else 320)
        if panel is None or panel not in self._dirty_plot_panels:
            return
        if panel is self.plot_integrated:
            self.integrate()
            return
        self._dirty_plot_panels.discard(panel)
        if panel.canvas is not None:
            panel.canvas.draw_idle()

    def show_help(self):
        HelpDialog("XY Help", XY_HELP_HTML, self).exec()

    def _set_batch_running(self, running):
        self.load_button.setEnabled(not running)
        self.load_button.setText("Loading…" if running else "Load and Plot")

    def process(self):
        if self.batch_running:
            return
        try:
            f = self.fields
            path = self.main.data_path()
            if not os.path.exists(path):
                raise ValueError("Please select a valid event-data file or folder.")
            processor = XYProcessor_t(
                path, [float(f["t_min"].text()), float(f["t_max"].text())],
                [float(f["x_min"].text()), float(f["x_max"].text())],
                [float(f["y_min"].text()), float(f["y_max"].text())],
                [int(f["bin_x"].text()), int(f["bin_y"].text())], int(f["bin_t"].text()),
                f["order"].text(), f["delimiter"].text(),
                self.main.data_suffix(), float(f["trig"].text()),
                rotation_deg=self.main.rotation_deg(),
            )
            processor.use_event_cache = True  # reuse parsed files across runs
            self.main.set_running("xy")
            self._start_async_batch(
                lambda progress, cancelled: (processor, processor.run(progress=progress, cancelled=cancelled), path),
                self._process_succeeded,
                self._process_failed, with_progress=True,
            )
        except Exception as exc:
            self.main.set_idle("xy", error=True)
            _show_error(self, "XY processing error", exc)

    @QtCore.Slot(object)
    def _process_succeeded(self, payload):
        try:
            processor, result, path = payload
            hist_2d, x, y, hist_t, t, lens_std = result
            self._result_processor = processor
            self.result_file_count = len(getattr(processor, "accepted_files", ()) or ()) or None
            self.apply_analysis_result(
                hist_2d, x, y, hist_t, t, lens_std,
                processor.hist_tx, processor.hist_ty, processor.load_path, processor.rotation_deg,
                point_cloud_tuv=processor.point_cloud_tuv,
                accepted_event_count=processor.accepted_event_count,
            )
            self.main.set_complete("xy")
        except Exception as exc:
            self._process_failed(exc)

    @QtCore.Slot(object)
    def _process_failed(self, exc):
        if isinstance(exc, ProcessingCancelled):
            self.main.set_idle("xy")
            self.result_status.setText("Analysis cancelled; no new result was applied")
            return
        self.main.set_idle("xy", error=True)
        _show_error(self, "XY processing error", exc)

    def apply_analysis_result(self, hist_2d, x, y, hist_t, t, lens_std, hist_tx, hist_ty,
                              directory, rotation_deg, point_cloud_tuv=None,
                              accepted_event_count=None, source_file="", fit_state=None):
        self._fit_state = fit_state if fit_state is not None else {
            "results": {}, "requests": {}, "source": str(source_file),
        }
        self.fit_status.setText("")
        self.fit_status.hide()
        self.hist_2d, self.x, self.y = hist_2d, x, y
        self.hist_t, self.t, self.lens_std = hist_t, t, lens_std
        self.hist_tx, self.hist_ty = hist_tx, hist_ty
        self.point_cloud_tuv = point_cloud_tuv
        self.point_cloud_total_events = (
            int(accepted_event_count) if accepted_event_count is not None else 0
        )
        if self.point_cloud_window is not None and self.point_cloud_window.isVisible() and point_cloud_tuv is not None \
                and len(point_cloud_tuv) > 0:
            self.point_cloud_window.set_point_cloud_data(
                point_cloud_tuv, self.point_cloud_total_events
            )
        # A fit belongs to one processed snapshot and must not leak into the
        # next batch.
        for lines in (
            self.fit_line_tof, self.fit_line_x, self.fit_line_y,
            self.realcloud_line_x, self.realcloud_line_y,
        ):
            self._remove_lines(lines)
        self.fitted_tof_temperature_K = None
        self._result_values = {}
        self.analysis_directory = str(directory)
        self.analysis_source_file = str(source_file)
        self.analysis_rotation_deg = float(rotation_deg)
        self.x_centers, self.y_centers, self.t_centers = map(bin_centers, (self.x, self.y, self.t))
        self.x_distribution = np.sum(self.hist_2d * (np.diff(self.y) * 1000.0)[None, :], axis=1)
        self.y_distribution = np.sum(self.hist_2d * (np.diff(self.x) * 1000.0)[:, None], axis=0)
        self.counts = float(np.sum(self.hist_t * np.diff(self.t) * 1000.0))
        self.hist_2d_plot = self.hist_2d.T
        self.X, self.Y = np.meshgrid(self.x_centers, self.y_centers)
        self.plot_2d(); self.plot_tof_data(); self._plot_marginal("x"); self._plot_marginal("y")
        self._refresh_results()
        self._refresh_integrated()

    def _require_data(self):
        if not hasattr(self, "hist_2d"):
            raise ValueError("Load XY data first.")

    def plot_2d(self):
        try:
            self._require_data()
            mode = int(self.display_mode.currentData())
            names = {1: "linear", 2: "logarithmic", 3: "square-root"}
            shot = f" · {self.analysis_source_file}" if self.analysis_source_file else ""
            self.hist_2d_title = (f"Atomic density ({names[mode]} scale) · "
                                  f"θ = {self.analysis_rotation_deg:.6g}°{shot}")
            joint_norm = density_norm(
                np.concatenate((self.hist_tx.ravel(), self.hist_ty.ravel())), mode
            )
            geometry = (self.x.copy(), self.y.copy(), self.t.copy())
            previous_geometry = getattr(self, "_plot2d_geometry", None)
            rebuild = (
                self.plot2d.canvas is None
                or previous_geometry is None
                or any(
                    not np.array_equal(old, new)
                    for old, new in zip(previous_geometry, geometry)
                )
            )
            if rebuild:
                # Match the 1D XY/TOF canvas geometry to avoid shifting the toolbar.
                fig = plt.figure(figsize=(6.2, 4.2), layout="constrained")
                fig.export_size_in = (DOUBLE_COLUMN_IN, 3.9)
                grid = fig.add_gridspec(2, 2, width_ratios=(1.0, 1.35))
                self.ax_2d = fig.add_subplot(grid[:, 0])
                self._ax_tx = fig.add_subplot(grid[0, 1])
                self._ax_ty = fig.add_subplot(grid[1, 1], sharex=self._ax_tx)

                self._uv_mesh = self.ax_2d.pcolormesh(
                    self.x * UV_SCALE, self.y * UV_SCALE, self.hist_2d_plot, shading="auto", cmap=DENSITY_CMAP, rasterized=True,
                    norm=density_norm(self.hist_2d_plot, mode),
                )
                self._uv_colorbar = fig.colorbar(
                    self._uv_mesh, ax=self.ax_2d, pad=0.02, fraction=0.07,
                )
                self._uv_colorbar.set_label("Flux density (kHz/mm²)")
                self.ax_2d.set(title="u-v density", xlabel="u (mm)", ylabel="v (mm)")
                self.ax_2d.set_aspect("equal", adjustable="box")
                self._tx_mesh = self._ax_tx.pcolormesh(
                    self.t * T_SCALE, self.x * UV_SCALE, self.hist_tx.T, shading="auto", cmap=DENSITY_CMAP, rasterized=True,
                    norm=joint_norm,
                )
                self._ax_tx.set(title="t-u density", ylabel="u (mm)")
                self._ax_tx.tick_params(labelbottom=False)
                self._ty_mesh = self._ax_ty.pcolormesh(
                    self.t * T_SCALE, self.y * UV_SCALE, self.hist_ty.T, shading="auto", cmap=DENSITY_CMAP, rasterized=True,
                    norm=joint_norm,
                )
                self._joint_colorbar = fig.colorbar(
                    self._tx_mesh, ax=(self._ax_tx, self._ax_ty),
                    pad=0.02, fraction=0.07,
                )
                self._joint_colorbar.set_label("Flux density (kHz/mm)")
                self._ax_ty.set(
                    xlabel="Arrival time (ms)", ylabel="v (mm)", title="t-v density",
                )
                for axis in (self.ax_2d, self._ax_tx, self._ax_ty):
                    style_axes(axis)
                self._plot2d_suptitle = fig.suptitle(self.hist_2d_title, fontsize=9, color=PALETTE["grey"])
                self._plot2d_geometry = geometry
                self._install_selector("uv", self.ax_2d)
            else:
                fig = self.plot2d.canvas.figure
                uv_norm = density_norm(self.hist_2d_plot, mode)
                self._uv_mesh.set_array(self.hist_2d_plot)
                self._uv_mesh.set_norm(uv_norm)
                self._tx_mesh.set_array(self.hist_tx.T)
                self._tx_mesh.set_norm(joint_norm)
                self._ty_mesh.set_array(self.hist_ty.T)
                self._ty_mesh.set_norm(joint_norm)
                self._uv_colorbar.update_normal(self._uv_mesh)
                self._joint_colorbar.update_normal(self._tx_mesh)
                self._plot2d_suptitle.set_text(self.hist_2d_title)
            self._set_plot_figure(
                self.plot2d, fig, name="XY.svg", freeze_layout=rebuild,
            )
        except Exception as exc:
            _show_error(self, "2D plot error", exc)

    def _count_note(self):
        if self.analysis_source_file:
            return f"Single shot {self.analysis_source_file} · N = {self.counts:,.1f}"
        return f"N = {self.counts:,.1f} ± {self.lens_std:,.1f} per accepted shot"

    def plot_tof_data(self):
        self._update_series_plot(
            self.plot_tof, "ax_tof", "tof_data_line",
            self.t_centers * T_SCALE, self.hist_t, note=self._count_note(),
            xlabel="Arrival time (ms)", ylabel="Flux (kHz)",
            color=PALETTE["blue"], name="TOF.svg", x_limits=self._window("t", self.t_centers, T_SCALE),
        )
        self.fit_line_tof = None

    def _plot_marginal(self, kind):
        axis_name = "u" if kind == "x" else "v"
        centers = getattr(self, f"{kind}_centers")
        self._update_series_plot(
            getattr(self, f"plot_{kind}"), f"ax_{kind}", f"{kind}_data_line",
            centers * UV_SCALE, getattr(self, f"{kind}_distribution"),
            note=f"{axis_name} marginal", xlabel=f"{axis_name} (mm)",
            ylabel="Flux density (kHz/mm)",
            color=PALETTE["blue" if kind == "x" else "orange"], name=f"{kind.upper()}.svg",
            x_limits=self._window(kind, centers, UV_SCALE),
        )
        setattr(self, f"fit_line_{kind}", None)
        setattr(self, f"realcloud_line_{kind}", None)
        self._update_cut_span(kind)

    def _update_cut_span(self, kind):
        """Shade the interval the u/v Gaussian fit excludes, as typed or dragged."""

        axis = getattr(self, f"ax_{kind}", None)
        if axis is None:
            return
        span = getattr(self, f"_cut_span_{kind}", None)
        if span is None or span.axes is not axis:
            span = axis.axvspan(0.0, 0.0, color=PALETTE["grey"], alpha=0.16, linewidth=0, zorder=0)
            setattr(self, f"_cut_span_{kind}", span)
        try:
            low, high = sorted(float(self.fields[f"{key}_{kind}"].text()) * UV_SCALE for key in ("cutmin", "cutmax"))
        except ValueError:
            low = high = 0.0
        span.set_x(low)
        span.set_width(high - low)
        span.set_visible(high > low)
        self._request_panel_draw(getattr(self, f"plot_{kind}"))

    def _window(self, edges_name, centers, scale=1.0):
        """Analysis window of an axis: its bin edges, else the data extent."""

        edges = getattr(self, edges_name, None)
        if edges is not None and len(edges) >= 2:
            return float(edges[0]) * scale, float(edges[-1]) * scale
        return float(np.min(centers)) * scale, float(np.max(centers)) * scale

    def _update_series_plot(self, panel, axis_name, line_name, x, y, *,
                            note, xlabel, ylabel, color, name, x_limits):
        rebuild = panel.canvas is None
        if rebuild:
            figure, axis = plt.subplots(
                figsize=(6.2, 4.2), constrained_layout=True,
            )
            figure.export_size_in = (SINGLE_COLUMN_IN, 2.7)
            line, = axis.plot(x, y, color=color, **HISTOGRAM_STYLE)
            style_axes(axis, subtle_grid=True)
            setattr(self, axis_name, axis)
            setattr(self, line_name, line)
            setattr(self, f"{axis_name}_note", add_note(axis))
            self._install_selector({"ax_tof": "tof", "ax_x": "x", "ax_y": "y"}[axis_name], axis)
        else:
            figure = panel.canvas.figure
            axis = getattr(self, axis_name)
            line = getattr(self, line_name)
            line.set_data(x, y)
            legend = axis.get_legend()
            if legend is not None:
                legend.remove()
        getattr(self, f"{axis_name}_note").set_text(note)
        axis.set(xlabel=xlabel, ylabel=ylabel)
        # The horizontal axis is exactly the selected analysis window. Only
        # visible artists set the vertical scale: the drag selector keeps a
        # hidden rectangle on the axes that must not stretch the view.
        axis.relim(visible_only=True)
        axis.autoscale_view(scalex=False)
        axis.set_xlim(float(x_limits[0]), float(x_limits[1]))
        self._set_plot_figure(
            panel, figure, name=name, freeze_layout=rebuild,
        )
        return axis, line

    @staticmethod
    def _remove_lines(lines):
        if lines is not None:
            for line in lines:
                line.remove()

    @property
    def fits_running(self):
        return self.fit_queue.busy

    def _fit_data(self):
        self._require_data()
        return {
            "tof": (self.t_centers, self.hist_t),
            "x": (getattr(self, "x_centers", None), getattr(self, "x_distribution", None)),
            "y": (getattr(self, "y_centers", None), getattr(self, "y_distribution", None)),
        }

    def _submit_fit(self, kind, state, data, *, report_error):
        request = object()
        state["requests"][kind] = request
        state["results"].pop(kind, None)
        # What the fit reads besides the profile, to tell later edits apart.
        state.setdefault("inputs", {})[kind] = self._fit_input_values(kind)
        # Retain only copied 1-D profiles and captured scalar controls in jobs.
        # Neither the worker nor its result reads mutable GUI fields.
        try:
            coordinate, density = (np.array(values, copy=True) for values in data[kind])
            if kind == "tof":
                guess = float(self.fields["T_tof_uK"].text()) * 1e-6
                constants = self.arrival_model_constants()
                operation = lambda: fit_arrival_time(
                    coordinate, density, temperature_guess_K=guess, **constants,
                )
                tof = None
            else:
                p0 = None if self.auto_guess[kind].isChecked() else [
                    float(self.fields[f"{key}_{kind}"].text()) for key in ("A", "mean", "sigma", "offset")
                ]
                excluded = tuple(float(self.fields[f"{key}_{kind}"].text())
                                 for key in ("cutmin", "cutmax"))
                tof = float(self.fields["tof"].text())
                operation = lambda: fit_spatial_gaussian(
                    coordinate, density, p0, excluded_interval=excluded,
                )
            limits = (
                (float(coordinate.min()), float(coordinate.max())) if kind == "tof"
                else tuple(float(self.fields[f"{kind}_{edge}"].text())
                           for edge in ("min", "max"))
            )
        except Exception as error:
            self._fit_finished(kind, state, request, None, error, None, None, report_error)
            return
        if state is self._fit_state:
            self._clear_fit(kind)
            self._update_fit_status()
            self._refresh_integrated()
        if state.get("log") is not None:
            state["log"].mark_pending(state["source"], kind)
        self.fit_queue.submit(
            operation,
            lambda result: self._fit_finished(kind, state, request, result, None,
                                             limits, tof, report_error),
            lambda error: self._fit_finished(kind, state, request, None, error,
                                            limits, tof, report_error),
            label=f"{state['source'] or 'Current data'} · {kind.upper()}",
        )

    @QtCore.Slot()
    def _refresh_fit_queue_status(self):
        queue = self.fit_queue
        if queue.busy:
            self.fit_queue_status.setText(
                f"Fitting {queue.active_label} · {queue.pending_count} fit(s) waiting · "
                f"age {queue.age_s:.1f} s"
            )
            self.fit_queue_status.show()
            if not self.fit_queue_timer.isActive():
                self.fit_queue_timer.start()
        else:
            self.fit_queue_timer.stop()
            if queue.last_duration_s is not None:
                self.fit_queue_status.setText(f"Fit queue complete · last calculation {queue.last_duration_s * 1000:.0f} ms")
                self.fit_queue_status.show()

    def _refresh_results(self):
        """Counts and the displayed fits as a copyable read-out."""

        if not hasattr(self, "counts"):
            self.results_panel.set_rows(())
            return
        rows = [("Shot" if self.analysis_source_file else "Counts / shot",
                 self.analysis_source_file or f"{self.counts:,.1f} ± {self.lens_std:,.1f}")]
        if self.analysis_source_file:
            rows.append(("Counts", f"{self.counts:,.1f}"))
        for kind, label in (("tof", "T (arrival time)"), ("x", "u"), ("y", "v")):
            values = self._result_values.get(kind)
            if values is None:
                continue
            temperature, temperature_std, sigma_mm, sigma_std_mm = values
            rows.append((label if kind == "tof" else f"T {label}",
                         format_value_uncertainty(temperature * 1e6, temperature_std * 1e6, "µK")))
            if sigma_mm is not None:
                rows.append((f"σ {label}", format_value_uncertainty(sigma_mm, sigma_std_mm, "mm")))
        self.results_panel.set_rows(rows)
        self._apply_staleness()

    def _clear_fit(self, kind):
        self._result_values.pop(kind, None)
        self._remove_lines(getattr(self, f"fit_line_{kind}"))
        setattr(self, f"fit_line_{kind}", None)
        axis = getattr(self, f"ax_{kind}", None)
        if axis is not None and axis.get_legend() is not None:
            axis.get_legend().remove()
        if kind == "tof":
            self.fitted_tof_temperature_K = None
        panel = getattr(self, f"plot_{kind}")
        if panel.canvas is not None:
            self._request_panel_draw(panel)
        self._refresh_results()

    def _fit_finished(self, kind, state, request, result, error, limits, tof, report_error):
        if state["requests"].get(kind) is not request:
            return
        state["results"][kind] = (result, error, limits, tof)
        if state is not self._fit_state:
            return  # Completed old shots never overwrite the displayed shot.
        self._restore_fit_results(kind)
        if error is not None and report_error:
            _show_error(self, "Fit error", error)

    def _restore_fit_results(self, only=None):
        for kind, (result, error, limits, tof) in self._fit_state["results"].items():
            if only is not None and kind != only:
                continue
            self._clear_fit(kind)
            if error is None:
                try:
                    self._present_fit(kind, result, limits, tof)
                except Exception as exc:
                    self._fit_state["results"][kind] = (None, exc, limits, tof)
        self._update_fit_status()
        self._refresh_integrated()

    def _update_fit_status(self):
        state = self._fit_state
        parts = []
        for kind in ("tof", "x", "y"):
            if kind not in state["requests"]:
                continue
            label = {"tof": "TOF", "x": "u", "y": "v"}[kind]
            outcome = state["results"].get(kind)
            status = "Fitting…" if outcome is None else (
                "Fit failed" if outcome[1] is not None else "Fit complete")
            parts.append(f"{label}: {status}")
        source = state["source"]
        self.fit_status.setText((f"{source} — " if source and parts else "") + "; ".join(parts))
        self.fit_status.setVisible(bool(parts))
        self.fit_status.setToolTip("\n".join(
            f"{kind}: {outcome[1]}" for kind, outcome in state["results"].items()
            if outcome[1] is not None
        ))

    def _present_fit(self, kind, result, limits, tof):
        popt = result.parameters
        xx = np.linspace(*limits, 500 if kind == "tof" else 400)
        if kind == "tof":
            temp = temperature_from_velocity_width_K(popt[0])
            temp_std = 2 * temp * result.parameter_std[0] / popt[0]
            self.fitted_tof_temperature_K = float(temp)
            self.fit_line_tof = self.ax_tof.plot(
                xx * T_SCALE, arrival_time_density(xx, *popt, **(getattr(result, "model_kwargs", None) or {})),
                color=PALETTE["red"], linewidth=1.8, label="Arrival-time fit")
            self.fit_tof_legend = "T = " + format_value_uncertainty(temp * 1e6, temp_std * 1e6, "µK")
            self.ax_tof.legend(title=self.fit_tof_legend, loc=FIT_LEGEND_LOC)
            self._result_values["tof"] = (temp, temp_std, None, None)
            self._refresh_results()
            self._request_panel_draw(self.plot_tof)
        else:
            axis_symbol = "u" if kind == "x" else "v"
            axis = getattr(self, f"ax_{kind}")
            temp = temperature_from_spatial_sigma_K(popt[2], tof)
            temp_std = 2 * temp * result.parameter_std[2] / popt[2]
            sigma_mm, sigma_std_mm = popt[2] * 1e3, result.parameter_std[2] * 1e3
            legend = (f"$T_{axis_symbol}$ = {format_value_uncertainty(temp * 1e6, temp_std * 1e6, 'µK')}\n"
                      f"$\\sigma_{axis_symbol}$ = {format_value_uncertainty(sigma_mm, sigma_std_mm, 'mm')}")
            lines = axis.plot(xx * UV_SCALE, gaussian_full(xx, *popt), color=PALETTE["red"], linewidth=1.8,
                              label="Gaussian fit")
            axis.legend(title=legend, loc=FIT_LEGEND_LOC)
            self._result_values[kind] = (temp, temp_std, sigma_mm, sigma_std_mm)
            self._refresh_results()
            setattr(self, f"fit_line_{kind}", lines)
            setattr(self, f"fit_{kind}_legend", legend)
            self._request_panel_draw(getattr(self, f"plot_{kind}"))

    def _request_fit(self, kind, *, report_error=True):
        try:
            data = self._fit_data()
            self._submit_fit(kind, self._fit_state, data, report_error=report_error)
        except Exception as exc:
            if report_error:
                _show_error(self, "Fit error", exc)

    def fit_tof(self, *, report_error=True):
        self._request_fit("tof", report_error=report_error)

    def fit_x(self, *, report_error=True):
        self._request_fit("x", report_error=report_error)

    def fit_y(self, *, report_error=True):
        self._request_fit("y", report_error=report_error)

    def arrival_model_constants(self):
        return {
            "drop_distance_m": float(self.fields["drop_distance_m"].text()),
            "gravity_m_s2": float(self.fields["gravity_m_s2"].text()),
        }

    def _fit_summaries(self):
        """Displayed fit results in physical units, for export.

        Each entry records the inputs its fit used (``tof_s``, ``model_kwargs``)
        and whether those fields were edited since (``outdated``).
        """

        outdated = self.outdated_fits()
        summaries = {}
        for kind, (result, error, _limits, tof) in self._fit_state["results"].items():
            if error is not None:
                summaries[kind] = {"status": "failed", "error": str(error)}
                continue
            entry = {"status": "ok", **summarize_fit(kind, result, tof)}
            entry["parameters"] = np.asarray(result.parameters).tolist()
            entry["parameter_std"] = np.asarray(result.parameter_std).tolist()
            entry["model_kwargs"] = dict(getattr(result, "model_kwargs", None) or {})
            entry["outdated"] = kind in outdated
            if kind in outdated:
                entry["inputs_changed_since_fit"] = list(outdated[kind])
            summaries[kind] = entry
        return summaries

    def _export_fit_inputs(self, fits):
        """``(tof_s, arrival constants)`` as the exported fits used them.

        A TOF, drop distance or g edited after fitting must not be recorded as
        the value behind the exported temperatures. The fields are read only
        where no exported fit used them; ``tof_s`` is ``None`` when the u and v
        fits used different TOFs (each fit entry has its own).
        """

        tofs = {entry["tof_s"] for entry in fits.values()
                if entry.get("status") == "ok" and entry.get("tof_s") is not None}
        if len(tofs) == 1:
            tof_s = tofs.pop()
        elif tofs:
            tof_s = None
        else:
            tof_s = float(self.fields["tof"].text())
        arrival = fits.get("tof", {})
        constants = dict(arrival.get("model_kwargs") or {}) if arrival.get("status") == "ok" else {}
        return tof_s, constants or self.arrival_model_constants()

    def export_data(self):
        try:
            self._require_data()
            processor = getattr(self, "_result_processor", None)
            files, accepted = list(processor.files), list(processor.accepted_files)
            directory = Path(processor.load_path)
            default = directory / "xy_export.npz"
            filename, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "Export XY data", str(default), "NumPy archive (*.npz)",
            )
            if not filename:
                return
            fits = self._fit_summaries()
            tof_s, arrival_constants = self._export_fit_inputs(fits)
            parameters = {**(self.main.result_parameters("xy") or {}), "tof_s": tof_s}
            path = export_xy(
                filename,
                arrays={
                    "density_uv_kHz_per_mm2": self.hist_2d, "u_edges_m": self.x, "v_edges_m": self.y,
                    "flux_t_kHz": self.hist_t, "t_edges_s": self.t,
                    "density_tu_kHz_per_mm": self.hist_tx, "density_tv_kHz_per_mm": self.hist_ty,
                },
                parameters=parameters,
                directory=directory,
                files=files,
                fits=fits,
                model_constants={
                    **arrival_constants,
                    "species": "He-4", "mass_kg": HELIUM4_MASS_KG,
                },
                summary={
                    "accepted_files": accepted,
                    "mean_count_per_accepted_shot": self.counts,
                    "count_std_between_shots": self.lens_std,
                    "rotation_deg": self.analysis_rotation_deg,
                },
            )
            self.result_status.setText(f"Exported {path.name} with {path.stem}.provenance.json")
        except Exception as exc:
            _show_error(self, "XY export error", exc)

    def show_3d(self):
        try:
            self._require_data()
            if self.point_cloud_tuv is None or len(self.point_cloud_tuv) == 0:
                raise ValueError(
                    "No event point-cloud sample is available. Reload XY data with this version first."
                )
            window = self.point_cloud_window
            if window is None:
                window = PointCloudWindow(
                    self.point_cloud_tuv,
                    self.point_cloud_total_events,
                    self,
                )
                self.point_cloud_window = window
                self.windows.append(window)
            window.show()
            window.raise_()
            window.activateWindow()
            window.view.update()
        except Exception as exc:
            _show_error(self, "3D point-cloud error", exc)

    def show_realcloud(self):
        try:
            self._require_data()
            if self.counts <= 0.0:
                raise ValueError("Measured count must be positive for thermal extrapolation.")

            transverse_temp = float(self.fields["T_uv_uK"].text()) * 1e-6
            temp_source = "transverse input assumption"
            temp_text = (
                rf"$T_{{uv}}={transverse_temp*1e6:.2f}$ µK "
                "(input assumption; independent of arrival-time temperature)"
            )
            tof = float(self.fields["tof"].text())
            result = thermal_mcp_extrapolation(
                self.counts,
                transverse_temp,
                tof,
                (self.x[0], self.x[-1]),
                (self.y[0], self.y[-1]),
                self.t[-1] - self.t[0],
            )
            self.thermal_extrapolation = result
            thermal = thermal_cloud_2d(
                self.X,
                self.Y,
                transverse_temp,
                result.peak_flux_density_kHz_mm2,
                tof,
            )
            mode = int(self.display_mode.currentData())
            shared_norm = density_norm(
                np.concatenate((self.hist_2d_plot.ravel(), thermal.ravel())), mode
            )
            fig = plt.figure(figsize=(8.6, 5.6), layout="constrained")
            grid = fig.add_gridspec(2, 2, height_ratios=(1.0, 0.34))
            axes = (
                fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
            )
            summary_ax = fig.add_subplot(grid[1, :])
            x_mm = self.x * 1e3
            y_mm = self.y * 1e3
            for ax, data, title in zip(
                axes, (self.hist_2d_plot, thermal), ("Measured", "Ideal thermal model")
            ):
                mesh = ax.pcolormesh(
                    x_mm, y_mm, data, shading="auto", cmap=DENSITY_CMAP, rasterized=True, norm=shared_norm
                )
                ax.set(title=title, xlabel="u (mm)")
                ax.set_aspect("equal", adjustable="box")
                style_axes(ax)
            axes[0].set_ylabel("v (mm)")
            axes[1].tick_params(labelleft=False)
            # Attached to both maps so it matches their height, not the grid row.
            colorbar = fig.colorbar(mesh, ax=axes, shrink=1.0, aspect=25, pad=0.02)
            colorbar.set_label("Flux density (kHz/mm²)")

            summary_ax.axis("off")
            summary_ax.text(
                0.0, 0.90, "Thermal extrapolation", transform=summary_ax.transAxes,
                va="top", fontsize=10,
            )
            summary = (
                temp_text
                + "   |   "
                + rf"$\sigma_{{\rm MCP}}={result.sigma_m*1e3:.2f}$ mm"
                + "\n"
                + rf"$N_{{\rm MCP}}={result.measured_counts:.1f}$ counts/shot"
                + "   |   "
                + rf"$f_{{\rm MCP}}={result.acceptance_fraction:.3f}$"
                + "   |   "
                + rf"$N_{{\rm ideal}}={result.ideal_counts:.1f}$ counts/shot"
            )
            summary_ax.text(
                0.0, 0.66, summary, transform=summary_ax.transAxes, va="top",
                linespacing=1.45,
            )
            summary_ax.text(
                0.0,
                0.02,
                "Nideal is a model-derived infinite-plane detected count per accepted shot in the selected arrival-time "
                "window; it is not efficiency-corrected. The model assumes a centered thermal cloud with one shared "
                "transverse temperature Tuv, independent of the arrival-time temperature, and treats the selected u/v "
                "edges as the MCP boundaries.",
                transform=summary_ax.transAxes,
                va="bottom",
                color=PALETTE["grey"],
                fontsize=6.7,
                linespacing=1.35,
                wrap=True,
            )
            self._show_window(
                "Measured cloud and ideal thermal extrapolation",
                fig,
                "thermal_mcp_extrapolation.svg",
            )

            label = (
                rf"Ideal thermal model, $T_{{uv}}={transverse_temp*1e6:.2f}$ µK "
                f"({temp_source})"
            )
            for kind, model in (
                ("x", np.sum(thermal * (np.diff(self.y) * 1e3)[:, None], axis=0)),
                ("y", np.sum(thermal * (np.diff(self.x) * 1e3)[None, :], axis=1)),
            ):
                self._remove_lines(getattr(self, f"realcloud_line_{kind}"))
                axis = getattr(self, f"ax_{kind}")
                setattr(self, f"realcloud_line_{kind}", axis.plot(
                    getattr(self, f"{kind}_centers") * UV_SCALE, model, color=PALETTE["teal"], label=label,
                ))
                # Rebuilding the legend must keep the fitted T/σ title of an existing fit.
                fitted = bool(getattr(self, f"fit_line_{kind}", None))
                axis.legend(title=getattr(self, f"fit_{kind}_legend", None) if fitted else None,
                            loc=FIT_LEGEND_LOC)
                self._request_panel_draw(getattr(self, f"plot_{kind}"))
            self._refresh_integrated()
        except Exception as exc:
            _show_error(self, "Thermal reference error", exc)

    def _below_uv_map(self, axis, _renderer):
        """Axes locator: the map's drawn width, the axis' own laid-out height."""

        from matplotlib.transforms import Bbox

        own = axis.get_position(original=True)
        uv = getattr(self, "_integrated_ax_uv", None)
        if uv is None or uv.figure is not axis.figure:
            return own
        uv.apply_aspect()
        drawn = uv.get_position(original=False)
        return Bbox.from_extents(drawn.x0, own.y0, drawn.x1, own.y1)

    def _refresh_integrated(self):
        if self._defer_integrated_refresh:
            return
        required = (
            "x", "y", "hist_2d_plot", "x_centers", "y_centers",
            "x_distribution", "y_distribution", "t_centers", "hist_t",
        )
        if all(hasattr(self, name) for name in required):
            if self.plot_integrated is self._current_plot_panel():
                self.integrate()
            else:
                self._dirty_plot_panels.add(self.plot_integrated)

    def integrate(self):
        try:
            self._require_data()
            mode = int(self.display_mode.currentData())
            scale_name = {1: "linear", 2: "log", 3: "sqrt"}[mode]
            geometry = (self.x.copy(), self.y.copy(), self.t.copy())
            previous_geometry = getattr(self, "_integrated_geometry", None)
            rebuild = (
                self.plot_integrated.canvas is None
                or previous_geometry is None
                or any(
                    not np.array_equal(old, new)
                    for old, new in zip(previous_geometry, geometry)
                )
            )
            if rebuild:
                if self.plot_integrated.canvas is None:
                    fig = plt.figure(figsize=(8.6, 6.8), layout="constrained")
                    fig.export_size_in = (DOUBLE_COLUMN_IN, 5.6)
                else:
                    fig = self.plot_integrated.canvas.figure
                    fig.clear()
                    fig.set_layout_engine("constrained")
                # The empty third column keeps the colour-bar label apart from
                # the v marginal's flux label, which read as one doubled label.
                grid = fig.add_gridspec(
                    2, 4, width_ratios=(1.0, 0.055, 0.12, 1.0),
                )
                self._integrated_ax_uv = fig.add_subplot(grid[0, 0])
                self._integrated_colorbar_ax = fig.add_subplot(grid[0, 1])
                self._integrated_ax_v = fig.add_subplot(grid[0, 3])
                self._integrated_ax_u = fig.add_subplot(grid[1, 0])
                self._integrated_ax_t = fig.add_subplot(grid[1, 3])
                # The u marginal spans exactly the width of the equal-aspect
                # u-v map above it, so a feature can be read straight down.
                self._integrated_ax_u.set_axes_locator(self._below_uv_map)

                self._integrated_uv_mesh = self._integrated_ax_uv.pcolormesh(
                    self.x * 1e3, self.y * 1e3, self.hist_2d_plot,
                    shading="auto", cmap=DENSITY_CMAP, rasterized=True,
                    norm=density_norm(self.hist_2d_plot, mode),
                )
                self._integrated_colorbar = fig.colorbar(
                    self._integrated_uv_mesh,
                    cax=self._integrated_colorbar_ax,
                )
                self._integrated_colorbar.set_label("Flux density (kHz/mm²)")
                self._integrated_colorbar_ax.yaxis.set_label_position("left")
                self._integrated_colorbar_ax.yaxis.set_ticks_position("right")
                self._integrated_ax_uv.set(
                    xlabel="u (mm)", ylabel="v (mm)",
                )
                self._integrated_ax_uv.set_aspect("equal", adjustable="box")
                self._integrated_v_line, = self._integrated_ax_v.plot(
                    self.y_centers * UV_SCALE, self.y_distribution,
                    color=PALETTE["orange"], **HISTOGRAM_STYLE,
                )
                self._integrated_u_line, = self._integrated_ax_u.plot(
                    self.x_centers * UV_SCALE, self.x_distribution,
                    color=PALETTE["blue"], **HISTOGRAM_STYLE,
                )
                self._integrated_t_line, = self._integrated_ax_t.plot(
                    self.t_centers * T_SCALE, self.hist_t,
                    color=PALETTE["blue"], **HISTOGRAM_STYLE,
                )
                self._integrated_ax_v.set(
                    title="v marginal", xlabel="v (mm)",
                    ylabel="Flux density (kHz/mm)",
                )
                self._integrated_ax_u.set(
                    title="u marginal", xlabel="u (mm)",
                    ylabel="Flux density (kHz/mm)",
                )
                self._integrated_ax_t.set(
                    title="Arrival-time distribution", xlabel="Arrival time (ms)",
                    ylabel="Flux (kHz)",
                )
                style_axes(self._integrated_ax_uv)
                for axis in (self._integrated_ax_v, self._integrated_ax_u, self._integrated_ax_t):
                    style_axes(axis, subtle_grid=True)
                self._integrated_suptitle = fig.suptitle("", fontsize=9, color=PALETTE["grey"])
                self._integrated_overlay_lines = []
                self._integrated_geometry = geometry
            else:
                fig = self.plot_integrated.canvas.figure

            self._integrated_uv_mesh.set_array(self.hist_2d_plot)
            self._integrated_uv_mesh.set_norm(
                density_norm(self.hist_2d_plot, mode)
            )
            self._integrated_colorbar.update_normal(self._integrated_uv_mesh)
            self._integrated_ax_uv.set_title(
                f"u-v density ({scale_name}), θ = {self.analysis_rotation_deg:.6g}°"
            )
            self._integrated_v_line.set_data(
                self.y_centers * UV_SCALE, self.y_distribution,
            )
            self._integrated_u_line.set_data(
                self.x_centers * UV_SCALE, self.x_distribution,
            )
            self._integrated_t_line.set_data(self.t_centers * T_SCALE, self.hist_t)

            for line in self._integrated_overlay_lines:
                line.remove()
            self._integrated_overlay_lines = []
            for axis in (
                self._integrated_ax_v, self._integrated_ax_u,
                self._integrated_ax_t,
            ):
                legend_artist = axis.get_legend()
                if legend_artist is not None:
                    legend_artist.remove()

            thermal_context = None
            for ax, kind, fit_label in (
                (self._integrated_ax_v, "y", "Gaussian fit"),
                (self._integrated_ax_u, "x", "Gaussian fit"),
                (self._integrated_ax_t, "tof", "Arrival-time fit"),
            ):
                fit_lines = getattr(self, f"fit_line_{kind}")
                ref_lines = getattr(self, f"realcloud_line_{kind}", None)
                legend = getattr(self, f"fit_{kind}_legend", None)
                for lines, line_color, short_label in (
                    (fit_lines, PALETTE["red"], fit_label),
                    (ref_lines, PALETTE["teal"], "Thermal model"),
                ):
                    if lines:
                        for line in lines:
                            # Single-page lines are already in mm.
                            overlay, = ax.plot(
                                line.get_xdata(),
                                line.get_ydata(),
                                color=line_color,
                                label=short_label,
                            )
                            self._integrated_overlay_lines.append(overlay)
                        if ref_lines and thermal_context is None:
                            thermal_context = ref_lines[0].get_label().replace(
                                "Ideal thermal model, ", ""
                            )
                if fit_lines or ref_lines:
                    ax.legend(title=legend if fit_lines else None, loc=FIT_LEGEND_LOC)
                ax.relim()
                ax.autoscale_view()
            self._integrated_suptitle.set_text(
                "Thermal model: " + thermal_context if thermal_context else ""
            )
            self._set_plot_figure(
                self.plot_integrated, fig, name="XY_TOF_integrated.svg",
                freeze_layout=rebuild,
            )
        except Exception as exc:
            _show_error(self, "Integrated figure error", exc)

    def _show_window(self, title, figure, name):
        window = FigureWindow(title, figure, name, self.analysis_directory, self)
        window.show()
        self.windows.append(window)
        window.destroyed.connect(lambda _object=None, closed=window: self._forget_window(closed))

    def _forget_window(self, window):
        self.windows = [kept for kept in self.windows if kept is not window]

    def settings(self):
        values = {key: edit.text() for key, edit in self.fields.items()}
        values.update({f"auto_p0_{kind}": box.isChecked() for kind, box in self.auto_guess.items()})
        return values
