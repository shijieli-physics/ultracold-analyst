"""Models interface components."""

from __future__ import annotations

from .gui_runtime import MaxNLocator, QtCore, QtWidgets, np, plt
from .CODT_alpha import CODT_simul
from .analysis_models import calculate_form_factor
from .gui_common import (
    APP_DIR, NumericEntry, UnitEntry, _align_field_grids, _button_grid, _field_grid, _grid_widget,
    _section_label,
    _secondary_label, _shortcut_text, _show_error, _sidebar_layout,
)
from .gui_help import FF_HELP_HTML, HelpDialog, OD_HELP_HTML
from .gui_widgets import PlotPanel, PotentialSurfaceWindow, ResultsPanel
from .gui_workers import AsyncBatchMixin


def _numeric_field_values(fields):
    """Field values as numbers (text when not a number), to compare inputs."""

    values = {}
    for key, edit in fields.items():
        try:
            values[key] = float(edit.text())
        except ValueError:
            values[key] = edit.text()
    return values


def _sync_module_freshness(main, module, stale, detail):
    """Grey the tab light while a shown result predates the inputs."""

    state = main.module_states.get(module)
    if stale and state == "complete":
        main.set_module_state(module, "idle", detail)
    elif not stale and state == "idle" and main.module_details.get(module) == detail:
        main.set_module_state(module, "complete")


OD_STALE_DETAIL = "Inputs changed since the last simulation"
FF_STALE_DETAIL = "Inputs changed since the last calculation"
SURFACE_STALE_SUFFIX = "  ·  outdated: inputs changed, press Show 3D Potential"
from .plot_style import DOUBLE_COLUMN_IN, PALETTE, style_axes


class ODTab(QtWidgets.QWidget, AsyncBatchMixin):
    SURFACE_GRID_POINTS = 101

    def __init__(self, main, defaults):
        super().__init__()
        self.main = main
        self._init_async_batch()
        self.surface_window = None
        sidebar, main_area = _sidebar_layout(self)
        self.fields = {}

        def field(key, unit=None, tooltip=""):
            value = defaults.get(key, 0)
            edit = UnitEntry(value, unit) if unit else NumericEntry(value)
            edit.setMinimumWidth(54)
            edit.setMaximumWidth(78)
            edit.setAccessibleName(key)
            if tooltip:
                edit.setToolTip(tooltip)
            self.fields[key] = edit
            return edit

        # The two beams side by side, one physical quantity per row.
        sidebar.addWidget(_section_label("Beams"))
        beams, grid = _grid_widget()
        for column, title in ((1, "H beam"), (2, "V beam")):
            grid.addWidget(_secondary_label(title), 0, column)
        for row, (label, first, second, unit) in enumerate((
            ("Voltage (V)", "beam1_V", "beam2_V", None),
            ("P–V ratio (W/V)", "k1", "k2", None),
            ("Waist w₀ (µm)", "beam1_w0", "beam2_w0", "µm"),
        ), start=1):
            grid.addWidget(QtWidgets.QLabel(label), row, 0)
            grid.addWidget(field(first, unit), row, 1)
            grid.addWidget(field(second, unit), row, 2)
        sidebar.addWidget(beams)

        sidebar.addWidget(_section_label("Geometry and fit"))
        geometry, grid = _grid_widget()
        grid.addWidget(QtWidgets.QLabel("V-beam centre (µm)"), 0, 0, 1, 3)
        for column, axis_name in enumerate("xyz"):
            grid.addWidget(_secondary_label(f"{axis_name}₀"), 1, column)
            grid.addWidget(field(f"beam2_d{axis_name}_um", tooltip=f"V-beam waist-centre {axis_name}₀ (µm)"),
                           2, column)
        grid.addWidget(QtWidgets.QLabel("Cross angle (°)"), 3, 0, 1, 2)
        grid.addWidget(field("cross_angle"), 3, 2)
        grid.addWidget(QtWidgets.QLabel("Fit half-width (µm)"), 4, 0, 1, 2)
        grid.addWidget(field("fit_half_width_um"), 4, 2)
        sidebar.addWidget(geometry)

        sidebar.addWidget(_section_label("Plot range (× w₀,max)"))
        ranges, grid = _grid_widget()
        for column, axis_name in enumerate("xyz"):
            grid.addWidget(_secondary_label(axis_name), 0, column)
            grid.addWidget(field(f"{axis_name}_waist_multiples",
                                 tooltip=f"{axis_name} plot extends from −N w₀,max to +N w₀,max"), 1, column)
        sidebar.addWidget(ranges)

        simulate = QtWidgets.QPushButton("Simulate")
        simulate.setDefault(True)
        simulate.setToolTip(f"Calculate the trap profiles and harmonic frequencies (Enter or {_shortcut_text('Ctrl+R')})")
        self.simulate_button = simulate; simulate.clicked.connect(self.simulate)
        sidebar.addWidget(simulate)
        self.surface_plane = QtWidgets.QComboBox()
        for plane in ("xy", "xz", "yz"):
            self.surface_plane.addItem(plane, plane)
        saved_plane = str(defaults.get("surface_plane", "xy")).lower()
        plane_index = self.surface_plane.findData(saved_plane)
        self.surface_plane.setCurrentIndex(max(plane_index, 0))
        self.surface_plane.setToolTip("Plane of the 3-D potential surface; the omitted coordinate is zero.")
        self.surface_button = QtWidgets.QPushButton("Show 3D Potential")
        self.surface_button.clicked.connect(self.show_potential_surface)
        help_button = QtWidgets.QPushButton("Help"); help_button.clicked.connect(self.show_help)
        surface_row = QtWidgets.QHBoxLayout()
        surface_row.setContentsMargins(0, 0, 0, 0)
        surface_row.addWidget(self.surface_plane)
        surface_row.addWidget(self.surface_button, 1)
        sidebar.addLayout(surface_row)
        sidebar.addWidget(help_button)
        sidebar.addStretch(1)
        self.last_frequencies_Hz = None
        self.plot = PlotPanel(preserve_aspect=True, centered=True)
        # The trap summary sits under the profiles it describes, in the main
        # area that the fixed-aspect figure leaves empty.
        self.results = ResultsPanel("Trap", "Run Simulate to calculate the trap summary.")
        self.plot.set_footer(self.results)
        main_area.addWidget(self.plot, 1)
        # Inputs of the shown profiles/read-out and of the 3-D surface.
        self._result_values = None
        self._surface_values = None
        for edit in self.fields.values():
            edit.textChanged.connect(lambda _text: self._refresh_stale())

    def _refresh_stale(self):
        """Mark the trap read-out, profiles and 3-D surface that predate the inputs."""

        current = _numeric_field_values(self.fields)
        stale = self._result_values is not None and current != self._result_values
        self.results.set_stale(stale, "The inputs changed after this simulation; press Simulate to update.")
        self.plot.set_stale(stale, "Outdated: inputs changed · Simulate to update")
        _sync_module_freshness(self.main, "od", stale, OD_STALE_DETAIL)
        header = getattr(self.surface_window, "header", None)
        if header is not None and self._surface_values is not None:
            base = getattr(self.surface_window, "_base_header", header.text())
            outdated = current != self._surface_values
            header.setText(base + (SURFACE_STALE_SUFFIX if outdated else ""))

    def show_help(self):
        HelpDialog("OD Simulator Help", OD_HELP_HTML, self).exec()

    @staticmethod
    def _simulation_from_values(values):
        simulation = CODT_simul(
            values["beam1_V"], values["beam2_V"], values["k1"], values["k2"],
            beam1_w0=values["beam1_w0"], beam2_w0=values["beam2_w0"],
            cross_angle=values["cross_angle"],
            fit_half_width_m=values["fit_half_width_um"] * 1e-6,
            beam2_center_offset_m=np.array([
                values["beam2_dx_um"], values["beam2_dy_um"],
                values["beam2_dz_um"],
            ]) * 1e-6,
        )
        return simulation

    def _set_batch_running(self, running):
        self.simulate_button.setEnabled(not running)
        self.surface_button.setEnabled(not running)

    def _start_simulation(self, *, surface):
        if self.batch_running:
            return
        try:
            values = {key: float(edit.text()) for key, edit in self.fields.items()}
            plane = str(self.surface_plane.currentData())
            points = self.SURFACE_GRID_POINTS
            multiples = tuple(values[f"{axis}_waist_multiples"] for axis in "xyz")
            def calculate():
                simulation = self._simulation_from_values(values)
                if surface:
                    data = simulation.potential_plane(plane, points=points, waist_multiples=multiples)
                else:
                    data = simulation.plot_profiles(waist_multiples=multiples)
                return values, simulation, data, plane
            self.main.set_running("od")
            self._start_async_batch(
                calculate,
                self._surface_succeeded if surface else self._simulation_succeeded,
                self._simulation_failed,
            )
        except Exception as exc:
            self._simulation_failed(exc)

    def simulate(self):
        self._start_simulation(surface=False)

    @QtCore.Slot(object)
    def _simulation_failed(self, exc):
        self.main.set_idle("od", error=True)
        _show_error(self, "ODT model error", exc)

    @QtCore.Slot(object)
    def _simulation_succeeded(self, payload):
        try:
            values, simul, (coordinates, profiles), _plane = payload
            fx, fy, fz = simul.quadratic_fit_frequencies_Hz
            fig, axs = plt.subplots(1, 3, figsize=(9.0, 3.7), layout="constrained")
            fig.export_size_in = (DOUBLE_COLUMN_IN, 2.9)
            fig.get_layout_engine().set(w_pad=0.05, h_pad=0.05, wspace=0.10)
            legend_handles = None
            for index, (axis_name, frequency_Hz, coordinate, profile, ax) in enumerate(
                zip("xyz", (fx, fy, fz), coordinates, profiles, axs)
            ):
                potential_line, = ax.plot(
                    coordinate * 1e6, profile * 1e6, color=PALETTE["blue"],
                    label="Potential",
                )
                fit_line, = ax.plot(
                    (simul.fit_coordinate_m + simul.trap_center_m[index]) * 1e6,
                    simul.quadratic_fit_profiles_K[index] * 1e6,
                    color=PALETTE["red"], linewidth=1.8,
                    label="Quadratic fit",
                )
                if legend_handles is None:
                    legend_handles = (potential_line, fit_line)
                ax.axvline(0, color=PALETTE["grey"], linewidth=0.7, linestyle="--")
                ax.set_xlim(coordinate[0] * 1e6, coordinate[-1] * 1e6)
                ax.set_xlabel(rf"${axis_name}$ (µm)")
                ax.set_title(
                    rf"$f_{axis_name} = {frequency_Hz:.2f}$ Hz",
                    loc="right", fontsize=7.8,
                )
                if index == 0:
                    ax.set_ylabel(r"Optical potential $U/k_B$ (µK)")
                x_limits = ax.get_xlim()
                y_limits = ax.get_ylim()
                x_ticks = MaxNLocator(nbins=3).tick_values(*x_limits)
                y_ticks = MaxNLocator(nbins=4).tick_values(*y_limits)
                ax.set_xticks(x_ticks[(x_ticks >= x_limits[0]) & (x_ticks <= x_limits[1])])
                ax.set_yticks(y_ticks[(y_ticks >= y_limits[0]) & (y_ticks <= y_limits[1])])
                style_axes(ax)
            fig.legend(
                legend_handles, ("Potential", "Quadratic fit"),
                loc="outside upper center", ncol=2, handlelength=1.6,
                columnspacing=1.2, fontsize=7.6,
            )
            fig.align_labels()
            self.last_frequencies_Hz = (float(fx), float(fy), float(fz))
            self.results.set_rows((
                ("fx", f"{fx:.2f} Hz"), ("fy", f"{fy:.2f} Hz"), ("fz", f"{fz:.2f} Hz"),
                ("Depth U₀/kB", f"{simul.trap_depth_K*1e6:.2f} µK"),
                ("Cross angle θ", f"{values['cross_angle']:.2f}°"),
                ("Trap centre r₀", f"({simul.trap_center_m[0]*1e6:.1f}, {simul.trap_center_m[1]*1e6:.1f}, "
                                   f"{simul.trap_center_m[2]*1e6:.1f}) µm"),
                ("V-beam centre rᵥ", f"({values['beam2_dx_um']:.1f}, {values['beam2_dy_um']:.1f}, "
                                     f"{values['beam2_dz_um']:.1f}) µm"),
                ("Fit half-width", f"{values['fit_half_width_um']:.1f} µm"),
            ))
            self.plot.set_figure(fig, name="ODT_potential.svg", directory=APP_DIR)
            self.main.set_complete("od")
            self._result_values = dict(values)
            self._refresh_stale()
        except Exception as exc:
            self.main.set_idle("od", error=True)
            _show_error(self, "ODT model error", exc)

    def show_potential_surface(self):
        self._start_simulation(surface=True)

    @QtCore.Slot(object)
    def _surface_succeeded(self, payload):
        try:
            values, _simulation, (first_m, second_m, potential_K), plane = payload
            window = self.surface_window
            if window is None:
                window = PotentialSurfaceWindow(
                    first_m, second_m, potential_K, plane, self,
                )
                self.surface_window = window
            else:
                window.set_surface_data(first_m, second_m, potential_K, plane)
            header = getattr(window, "header", None)
            if header is not None:
                window._base_header = header.text()
            window.show()
            window.raise_()
            window.activateWindow()
            window.view.update()
            self.main.set_complete("od")
            self._surface_values = dict(values)
            # The surface used the current fields; the 2-D profiles may not have.
            self._refresh_stale()
        except Exception as exc:
            self.main.set_idle("od", error=True)
            _show_error(self, "ODT surface error", exc)

    def settings(self):
        return {
            **{key: edit.text() for key, edit in self.fields.items()},
            "surface_plane": str(self.surface_plane.currentData()),
        }


class FFTab(QtWidgets.QWidget):
    def __init__(self, main, defaults):
        super().__init__()
        self.main = main
        sidebar, main_area = _sidebar_layout(self)
        self.fields = {}

        def field_grid(rows):
            return _field_grid(self.fields, defaults, rows, default=0)

        sidebar.addWidget(_section_label("Trap"))
        sidebar.addWidget(trap_grid := field_grid([
            (("fx", "fx (Hz)", None), ("fy", "fy (Hz)", None)),
            (("fz", "fz (Hz)", None),),
        ]))
        from_od = QtWidgets.QPushButton("From ODSimulator")
        from_od.setToolTip("Use the harmonic frequencies of the last ODSimulator result")
        from_od.clicked.connect(self.use_od_frequencies)
        sidebar.addWidget(from_od)
        sidebar.addWidget(_section_label("Cloud and detection"))
        sidebar.addWidget(cloud_grid := field_grid([
            (("Temperature", "T", "µK"), ("Counts", "Counts", None)),
            (("TOF", "TOF", "ms"), ("quantum_efficiency", "QE", None)),
            (("dx", "Res. x (µm)", None), ("dy", "Res. y (µm)", None)),
        ]))
        _align_field_grids(trap_grid, cloud_grid)
        self.fields["quantum_efficiency"].setToolTip("Detector quantum efficiency")
        self.fields["Counts"].setToolTip("Detected counts per shot")
        from_xy = QtWidgets.QPushButton("From XY result")
        from_xy.setToolTip(
            "Use the arrival-time temperature fit, the mean detected count per shot and the TOF of XYProcessor"
        )
        from_xy.clicked.connect(self.use_xy_result)
        sidebar.addWidget(from_xy)
        calculate = QtWidgets.QPushButton("Calculate")
        calculate.setDefault(True)
        calculate.setToolTip(f"Calculate the form factor and derived quantities (Enter or {_shortcut_text('Ctrl+R')})")
        calculate.clicked.connect(self.calculate)
        help_button = QtWidgets.QPushButton("Help"); help_button.clicked.connect(self.show_help)
        sidebar.addWidget(_button_grid([calculate, help_button]))
        sidebar.addStretch(1)

        self.results = ResultsPanel("Form factor", "Run Calculate to show g²(0), correlation scales and densities.")
        # Only the values are enlarged; the header and Copy match other pages.
        font = self.results.grid_widget.font()
        font.setPointSizeF(font.pointSizeF() * 1.15)
        self.results.grid_widget.setFont(font)
        self.results.setMaximumWidth(560)
        main_area.addWidget(self.results, 0, QtCore.Qt.AlignmentFlag.AlignTop)
        main_area.addStretch(1)
        self._result_values = None
        for edit in self.fields.values():
            edit.textChanged.connect(lambda _text: self._refresh_stale())

    def _refresh_stale(self):
        stale = (self._result_values is not None
                 and _numeric_field_values(self.fields) != self._result_values)
        self.results.set_stale(stale, "The inputs changed after this calculation; press Calculate to update.")
        _sync_module_freshness(self.main, "ff", stale, FF_STALE_DETAIL)

    def show_help(self):
        HelpDialog("FF Calculator Help", FF_HELP_HTML, self).exec()

    def use_od_frequencies(self):
        frequencies = getattr(self.main.od, "last_frequencies_Hz", None)
        if frequencies is None:
            self.main.show_status("Run ODSimulator first to obtain trap frequencies")
            return
        for key, value in zip(("fx", "fy", "fz"), frequencies):
            self.fields[key].setText(f"{value:.6g}")
        self.main.show_status("Trap frequencies copied from ODSimulator")

    def use_xy_result(self):
        xy = self.main.xy
        if not hasattr(xy, "counts"):
            self.main.show_status("Load XY data first")
            return
        self.fields["Counts"].setText(f"{xy.counts:.6g}")
        self.fields["TOF"].setText(xy.fields["tof"].text())
        temperature = getattr(xy, "fitted_tof_temperature_K", None)
        if temperature is not None:
            self.fields["Temperature"].setText(f"{float(temperature):.6g}")
            self.main.show_status("Temperature, counts and TOF copied from XYProcessor")
        else:
            self.main.show_status("Counts and TOF copied; fit the arrival time in XYProcessor for T")

    def calculate(self):
        self.main.set_running("ff")
        try:
            v = {key: float(edit.text()) for key, edit in self.fields.items()}
            result = calculate_form_factor([v["fx"], v["fy"], v["fz"]], v["Temperature"], v["Counts"], v["TOF"],
                                           [v["dx"] * 1e-6, v["dy"] * 1e-6], v["quantum_efficiency"])
            lx, ly, lz = result.correlation_lengths_m
            self.results.set_rows((
                ("Predicted g²(0)", f"{result.predicted_g2_zero:.6g}"),
                ("Correlation time", f"{result.correlation_time_s*1e6:.4g} µs"),
                ("Correlation length x / y / z", f"{lx*1e6:.4g} / {ly*1e6:.4g} / {lz*1e6:.4g} µm"),
                ("Thermal cloud σ", f"{result.thermal_cloud_sigma_m*1e6:.4g} µm"),
                ("Relative SNR (detected counts)", f"{result.relative_snr:.6g}"),
                ("Inferred atoms Ndet/QE", f"{result.inferred_atom_number:.6g}"),
                ("Peak spatial density", f"{result.peak_spatial_density_m3:.6g} m⁻³ "
                                         f"({result.peak_spatial_density_m3*1e-6:.6g} cm⁻³)"),
                ("Phase-space density n₀λdB³", f"{result.phase_space_density:.6g}"),
                ("Thermal de Broglie wavelength", f"{result.thermal_de_broglie_wavelength_m*1e9:.4g} nm"),
            ))
            self.main.set_complete("ff")
            self._result_values = dict(v)
        except Exception as exc:
            self.main.set_idle("ff", error=True)
            self._result_values = None
            self.results.set_rows((("Error", str(exc)),))
        self._refresh_stale()

    def settings(self): return {key: edit.text() for key, edit in self.fields.items()}
