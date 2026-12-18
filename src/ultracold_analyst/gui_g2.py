"""G2 interface components."""

from __future__ import annotations

from .gui_runtime import QtCore, QtWidgets, np, plt
from .analysis_models import estimate_g2_gaussian_p0, fit_g2_gaussian, gaussian_zero
from .gui_common import (
    _align_field_grids, _button_grid, _field_grid, _section_label, _set_stale_style, _show_error,
    _shortcut_text, _sidebar_layout, _text_input_fields,
)
from .gui_help import G2_HELP_HTML, HelpDialog
from .gui_widgets import PlotPanel, BatchProgressPanel, CollapsiblePanel, ResultsPanel
from .batch_processing import ProcessingCancelled
from .gui_workers import AsyncBatchMixin
from .plot_style import PALETTE, SINGLE_COLUMN_IN, add_note, format_value_uncertainty, style_axes
from .provenance import export_g2
from .txy692 import G2Processor_t
from pathlib import Path
import os

# Plotted separation units per axis (t, u, v); the analysis stays in SI.
AXIS_UNITS = (("µs", 1e6), ("mm", 1e3), ("mm", 1e3))


class G2Tab(QtWidgets.QWidget, AsyncBatchMixin):
    def __init__(self, main, defaults):
        super().__init__()
        self.main = main
        self.defaults = defaults
        self.x = self.g2 = self.error = self.G2 = None
        self.fit_line = None
        self.processor = None
        self.last_fit = None
        self._init_async_batch()

        sidebar, main_area = _sidebar_layout(self)
        self.fields = {}

        def field_grid(rows):
            return _field_grid(self.fields, defaults, rows, integer=("bins",), axis=("dim",))

        sidebar.addWidget(_section_label("Pair window and histogram"))
        sidebar.addWidget(pair_grid := field_grid([
            (("delta_t", "Dt", "µs"), ("dim", "Axis", None)),
            (("delta_x", "Du", "mm"), ("delta_y", "Dv", "mm")),
            (("bins", "Bins", None), ("cutoff", "Cutoff", "µs")),
            (("k", "k", None),),
        ]))
        self.fields["k"].setToolTip("Mixing parameter k passed unchanged to the G2 processor.")
        sidebar.addWidget(_section_label("Event selection"))
        self.selection_panel = field_grid([
            (("t_min", "t min", "ms"), ("t_max", "t max", "ms")),
            (("x_min", "u min", "mm"), ("x_max", "u max", "mm")),
            (("y_min", "v min", "mm"), ("y_max", "v max", "mm")),
        ])
        sidebar.addWidget(self.selection_panel)
        _align_field_grids(pair_grid, self.selection_panel)
        self.use_xy_button = QtWidgets.QPushButton("Use XY selection")
        self.use_xy_button.setToolTip(
            "Copy the t, u and v ranges from XYProcessor, for example after dragging them on the u-v map."
        )
        self.use_xy_button.clicked.connect(self.use_xy_selection)
        sidebar.addWidget(self.use_xy_button)

        self.process_button = QtWidgets.QPushButton("Process and Plot")
        self.process_button.setDefault(True)
        self.process_button.setToolTip(f"Recalculate with the current parameters (Enter or {_shortcut_text('Ctrl+R')})")
        self.process_button.clicked.connect(self.process)
        sidebar.addWidget(self.process_button)
        self.batch_progress = BatchProgressPanel(self.cancel_batch)
        sidebar.addWidget(self.batch_progress)
        self.result_status = QtWidgets.QLabel("No processed result")
        self.result_status.setWordWrap(True)
        sidebar.addWidget(self.result_status)
        self.export_button = QtWidgets.QPushButton("Export data…")
        self.export_button.setEnabled(False)
        self.export_button.setToolTip(f"Save g2, errors and G2 as CSV with a JSON provenance record ({_shortcut_text('Ctrl+E')})")
        self.export_button.clicked.connect(self.export_data)
        help_button = QtWidgets.QPushButton("Help")
        help_button.clicked.connect(self.show_help)
        sidebar.addWidget(_button_grid([self.export_button, help_button]))

        fit = QtWidgets.QWidget()
        fit_layout = QtWidgets.QVBoxLayout(fit)
        fit_layout.setContentsMargins(0, 0, 0, 0)
        sigma_unit = AXIS_UNITS[self._axis_index()][0]
        fit_layout.addWidget(field_grid([(("A", "A", None), ("sigma", "sigma", sigma_unit)),
                                         (("offset", "offset", None),)]))
        self.auto_p0 = QtWidgets.QCheckBox("Auto initial values")
        self.auto_p0.setToolTip(
            "Seed A, sigma and offset from the g² profile: offset from the outer half of the separations, "
            "A from the innermost bin, sigma from where the excess falls to e^(-1/2). "
            "Uncheck to use the values entered here."
        )
        self.auto_p0.setChecked(bool(defaults.get("auto_p0", True)))
        self.auto_p0.toggled.connect(self._auto_p0_toggled)
        fit_layout.addWidget(self.auto_p0)
        self._auto_p0_toggled(self.auto_p0.isChecked())
        self.fit_button = QtWidgets.QPushButton("Fit")
        self.fit_button.clicked.connect(self.fit)
        fit_layout.addWidget(self.fit_button)
        self.results_panel = ResultsPanel("Fit result", "Fit g² to show A, σ and the offset.")
        fit_layout.addWidget(self.results_panel)
        self.fit_panel = CollapsiblePanel("Gaussian fit", fit, expanded=True)
        sidebar.addWidget(self.fit_panel)
        self.fields["dim"].textChanged.connect(self._axis_changed)
        self.advanced_panel = CollapsiblePanel(
            "Advanced text input", _text_input_fields(self.fields, defaults, "deli"),
        )
        sidebar.addWidget(self.advanced_panel)

        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(70)
        self.log.setMaximumHeight(120)
        log_panel = QtWidgets.QWidget()
        log_layout = QtWidgets.QVBoxLayout(log_panel)
        log_layout.setContentsMargins(0, 0, 0, 0)
        log_layout.addWidget(self.log)
        clear = QtWidgets.QPushButton("Clear log")
        clear.clicked.connect(self.log.clear)
        log_layout.addWidget(clear, 0, QtCore.Qt.AlignmentFlag.AlignRight)
        self.log_panel = CollapsiblePanel("Log", log_panel, expanded=True)
        sidebar.addWidget(self.log_panel)
        sidebar.addStretch(1)

        self.plot = PlotPanel()
        main_area.addWidget(self.plot, 1)

    def mark_stale(self, stale):
        """Mark the status line, the fit read-out and the plot as outdated."""

        _set_stale_style(self.result_status, stale)
        self.results_panel.set_stale(stale, "The selection changed after this fit; process again to update.")
        self.plot.set_stale(stale, "Outdated: selection changed · Process and Plot to update")

    def _axis_index(self):
        try:
            return int(self.fields["dim"].text())
        except (KeyError, ValueError):
            return 0

    def _axis_changed(self, _text=""):
        # sigma is a separation along the selected axis: µs for t, mm for u/v.
        self.fields["sigma"].set_unit(AXIS_UNITS[self._axis_index()][0])

    def _auto_p0_toggled(self, automatic):
        for key in ("A", "sigma", "offset"):
            self.fields[key].setEnabled(not automatic)

    def use_xy_selection(self):
        """Copy the XY event selection (SI values) into the G2 selection."""

        xy_fields = self.main.xy.fields
        for key in ("t_min", "t_max", "x_min", "x_max", "y_min", "y_max"):
            self.fields[key].setText(xy_fields[key].text())
        self.main.show_status("Event selection copied from XYProcessor; press Enter or Process and Plot to apply")

    def show_help(self):
        HelpDialog("G2 Help", G2_HELP_HTML, self).exec()

    def _set_batch_running(self, running):
        self.process_button.setEnabled(not running)
        self.fit_button.setEnabled(not running and self.x is not None)
        self.export_button.setEnabled(not running and self.processor is not None)
        self.process_button.setText("Processing…" if running else "Process and Plot")

    def process(self):
        if self.batch_running:
            return
        try:
            f = self.fields
            delta = [float(f[key].text()) for key in ("delta_t", "delta_x", "delta_y")]
            t_range = [float(f[key].text()) for key in ("t_min", "t_max")]
            x_range = [float(f[key].text()) for key in ("x_min", "x_max")]
            y_range = [float(f[key].text()) for key in ("y_min", "y_max")]
            path = self.main.data_path()
            if not os.path.exists(path):
                raise ValueError("Please select a valid event-data file or folder.")
            processor = G2Processor_t(
                delta, path, int(f["bins"].text()), t_range, float(f["k"].text()),
                float(f["cutoff"].text()), int(f["dim"].text()), f["order"].text(),
                f["deli"].text(),
                self.main.data_suffix(), x_range, y_range,
                rotation_deg=self.main.rotation_deg(),
            )
            processor.use_event_cache = True  # reuse parsed files across runs
            context = {
                "dim": int(f["dim"].text()),
                "delta": delta,
                "bins": int(f["bins"].text()),
                "cutoff": float(f["cutoff"].text()),
                "rotation_deg": self.main.rotation_deg(),
            }
            self.main.set_running("g2")
            self.log.appendPlainText("Processing selected files…")
            self._start_async_batch(
                lambda progress, cancelled: (processor, processor.run(progress=progress, cancelled=cancelled), context),
                self._process_succeeded,
                self._process_failed, with_progress=True,
            )
        except Exception as exc:
            self.main.set_idle("g2", error=True)
            self.log.appendPlainText(f"Error: {exc}")
            _show_error(self, "G2 processing error", exc)

    @QtCore.Slot(object)
    def _process_succeeded(self, payload):
        try:
            processor, result, context = payload
            self.x, self.g2, self.error, self.G2 = result
            self.processor = processor
            self.result_file_count = processor.diagnostics.get("files_processed")
            self.last_fit = None
            self.export_button.setEnabled(True)
            self._draw(
                context["dim"], context["delta"], context["bins"],
                context["cutoff"], context["rotation_deg"],
            )
            self.log.appendPlainText("Processing completed successfully.")
            diagnostics = processor.diagnostics
            self.log.appendPlainText(
                f"Files {diagnostics['files_processed']}/{diagnostics['files_discovered']} | "
                f"mixed bins {diagnostics['valid_mixed_bins']}/{len(self.g2)} | "
                f"mixing {diagnostics['mixing_strategy']} | "
                f"normalization {diagnostics['normalization_status']}"
            )
            self.log.appendPlainText(f"Analysis frame: u-v at θ={diagnostics['rotation_deg']:.6g}°")
            jackknife = getattr(processor, "g2_error_jackknife", None)
            if jackknife is not None:
                comparable = np.isfinite(jackknife) & np.isfinite(self.error) & (self.error > 0)
                if comparable.any():
                    ratio = float(np.median(jackknife[comparable] / self.error[comparable]))
                    self.log.appendPlainText(
                        f"Jackknife cross-check: median jackknife/plotted error = {ratio:.3g} "
                        f"over {int(comparable.sum())} bins (exported as g2_error_jackknife)"
                    )
            self.main.set_complete("g2")
        except Exception as exc:
            self._process_failed(exc)

    @QtCore.Slot(object)
    def _process_failed(self, exc):
        if isinstance(exc, ProcessingCancelled):
            self.main.set_idle("g2")
            self.result_status.setText("Analysis cancelled; no new result was applied")
            self.log.appendPlainText(str(exc))
            return
        self.main.set_idle("g2", error=True)
        self.log.appendPlainText(f"Error: {exc}")
        _show_error(self, "G2 processing error", exc)

    def _draw(self, dim, delta, bins, cutoff, rotation_deg):
        axis_name = ("t", "u", "v")[dim]
        unit, scale = AXIS_UNITS[dim]
        note = (f"D{axis_name}/bin = {delta[dim] / bins * scale:.4g} {unit} · "
                f"cutoff = {cutoff * 1e6:.3g} µs · θ = {rotation_deg:.6g}°")
        x = self.x * scale
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.2, 5.0), sharex=True, constrained_layout=True)
        fig.export_size_in = (SINGLE_COLUMN_IN, 3.6)
        # Uncorrelated reference: g² = 1.
        ax1.axhline(1.0, color=PALETTE["grey"], linewidth=0.8, linestyle="--", zorder=0)
        ax1.errorbar(x, self.g2, yerr=self.error, fmt="o", color=PALETTE["blue"],
                     ecolor=PALETTE["grey"], markeredgecolor="white", markeredgewidth=0.35)
        if not np.any(np.isfinite(self.g2)):
            ax1.text(0.5, 0.5, "Normalized $g^2$ unavailable\n(no mixed-shot coincidences)",
                     transform=ax1.transAxes, ha="center", va="center", color=PALETTE["grey"])
        ax1.set(ylabel=rf"$g^2(\delta {axis_name})$")
        add_note(ax1, note)
        ax2.scatter(x, self.G2, s=18, color=PALETTE["teal"], edgecolors="white", linewidths=0.35)
        ax2.set(xlabel=rf"$\delta {axis_name}$ ({unit})", ylabel=rf"$G^2(\delta {axis_name})$")
        for ax in (ax1, ax2):
            style_axes(ax, subtle_grid=True)
        # Panel letters are added only when the figure is saved.
        fig.export_panel_labels = [(ax1, "a"), (ax2, "b")]
        self.ax_g2 = ax1
        self.fit_line = None
        self.results_panel.set_rows(())
        self.plot.set_figure(fig, name="g2.svg", directory=self.processor.load_path)

    def fit(self):
        try:
            if self.x is None:
                raise ValueError("Run the G2 analysis before fitting.")
            if self.fit_line is not None:
                self.fit_line.remove()
            if self.auto_p0.isChecked():
                p0 = list(estimate_g2_gaussian_p0(self.x, self.g2))
                # Show the seeds used; four digits are enough for a starting point.
                for key, value in zip(("A", "sigma", "offset"), p0):
                    self.fields[key].setText(f"{float(value):.4g}")
            else:
                p0 = [float(self.fields[key].text()) for key in ("A", "sigma", "offset")]
            result = fit_g2_gaussian(self.x, self.g2, self.error, p0)
            popt, perr = result.parameters, result.parameter_std
            fit_x = np.linspace(float(np.min(self.x)), float(np.max(self.x)), 400)
            dim = int(getattr(self.processor, "dim", self._axis_index()))
            unit, scale = AXIS_UNITS[dim]
            label = f"Gaussian fit, σ = {popt[1] * scale:.3g} {unit}"
            self.fit_line, = self.ax_g2.plot(fit_x * scale, gaussian_zero(fit_x, *popt), color=PALETTE["red"],
                                             linewidth=1.8, label=label)
            self.ax_g2.legend(loc="best")
            self.plot.canvas.draw_idle()
            # Display only, rounded like the XY read-outs: the uncertainty's two
            # significant figures set the decimals. The log keeps full precision.
            self.results_panel.set_rows((
                ("A", format_value_uncertainty(popt[0], perr[0])),
                ("σ", format_value_uncertainty(popt[1] * scale, perr[1] * scale, unit)),
                ("offset", format_value_uncertainty(popt[2], perr[2])),
                ("g² peak", f"{popt[2] + popt[0]:.4g}"),
            ))
            self.last_fit = {
                "model": "g2 = offset + A exp(-x^2 / (2 sigma^2))",
                "A": popt[0], "A_std": perr[0], "sigma": popt[1], "sigma_std": perr[1],
                "offset": popt[2], "offset_std": perr[2],
            }
            self.log.appendPlainText(
                f"A={popt[0]:.8g} ± {perr[0]:.2g}; sigma={popt[1]:.8g} ± {perr[1]:.2g}; "
                f"offset={popt[2]:.8g} ± {perr[2]:.2g}"
            )
        except Exception as exc:
            _show_error(self, "G2 fit error", exc)

    def export_data(self):
        try:
            if self.x is None or getattr(self, "processor", None) is None:
                raise ValueError("Run the G2 analysis before exporting.")
            processor = self.processor
            default = Path(processor.load_path) / f"g2_axis-{('t', 'u', 'v')[processor.dim]}.csv"
            filename, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "Export g2 data", str(default), "CSV (*.csv)",
            )
            if not filename:
                return
            parameters = dict(self.main.result_parameters("g2"))
            if self.last_fit is not None:
                parameters["gaussian_fit"] = self.last_fit
            path = export_g2(
                filename, x=self.x, g2=self.g2, g2_error=self.error, G2=self.G2,
                parameters=parameters, diagnostics=processor.diagnostics,
                directory=processor.load_path, files=processor.files,
                selected_counts=processor.selected_event_counts,
                extra_columns=self._extra_export_columns(),
            )
            self.log.appendPlainText(f"Exported {path} and {path.stem}.provenance.json")
        except Exception as exc:
            _show_error(self, "G2 export error", exc)

    def _extra_export_columns(self):
        jackknife = getattr(self.processor, "g2_error_jackknife", None)
        return {} if jackknife is None else {"g2_error_jackknife": jackknife}

    def settings(self):
        return {**{key: edit.text() for key, edit in self.fields.items()}, "auto_p0": self.auto_p0.isChecked()}
