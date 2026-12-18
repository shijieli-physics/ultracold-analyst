"""Widgets interface components."""

from __future__ import annotations

from .gui_runtime import (
    FigureCanvasQTAgg, NavigationToolbar2QT, QtCore, QtGui, QtWidgets, gl, np, pg,
    plt,
)
from .gui_common import (
    APP_DIR, ElidedPathEdit, _clear_layout, _link_button, _secondary, _secondary_label, _secondary_text_color, _section_label, _tabular_digits,
)
from pathlib import Path
from .plot_style import DOUBLE_COLUMN_IN, PALETTE, SINGLE_COLUMN_IN, add_panel_label
import time


class CollapsiblePanel(QtWidgets.QWidget):
    """Keep infrequent controls available without occupying the plot area."""

    def __init__(self, title, content, *, expanded=False, parent=None):
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.toggle = QtWidgets.QToolButton()
        self.toggle.setText(title)
        self.toggle.setCheckable(True)
        self.toggle.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        # A full-width, flat header in the section-label font, so collapsed
        # groups read as headings rather than as odd-sized buttons.
        self.toggle.setAutoRaise(True)
        self.toggle.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)
        self.toggle.setFont(QtWidgets.QApplication.font())
        self.toggle.setStyleSheet(
            "QToolButton { border: none; border-top: 1px solid rgba(0, 0, 0, 0.12); "
            "padding: 6px 0 2px 0; font-weight: 600; text-align: left; }"
        )
        self.content = content
        layout.addWidget(self.toggle)
        layout.addWidget(content)
        self.toggle.toggled.connect(self.set_expanded)
        self.toggle.setChecked(expanded)
        self.set_expanded(expanded)

    def set_expanded(self, expanded):
        self.content.setVisible(expanded)
        self.toggle.setArrowType(
            QtCore.Qt.ArrowType.DownArrow if expanded else QtCore.Qt.ArrowType.RightArrow
        )


class BatchProgressPanel(QtWidgets.QWidget):
    """Progress, elapsed time and cooperative offline-analysis cancellation."""

    def __init__(self, cancel, parent=None):
        super().__init__(parent)
        # Stacked so it fits a narrow parameter sidebar.
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.label = QtWidgets.QLabel()
        self.label.setWordWrap(True)
        self.bar = QtWidgets.QProgressBar()
        self.cancel_button = QtWidgets.QPushButton("Cancel analysis")
        self.cancel_button.clicked.connect(cancel)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.bar, 1)
        row.addWidget(self.cancel_button)
        layout.addWidget(self.label)
        layout.addLayout(row)
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(500)
        self.timer.timeout.connect(self._refresh)
        self.started = None
        self.stage = ""
        self.done = self.total = 0
        self.cancel_requested = False
        self.hide()

    def start(self):
        self.started = time.monotonic()
        self.stage = "Starting"
        self.done = self.total = 0
        self.cancel_requested = False
        self.bar.setRange(0, 0)
        self.cancel_button.setEnabled(True)
        self.cancel_button.show()
        self.bar.show()
        self.show()
        self.timer.start()
        self._refresh()

    def update_progress(self, stage, done, total):
        self.stage, self.done, self.total = stage, done, total
        self.bar.setRange(0, 1000 if total else 0)
        if total:
            self.bar.setValue(round(1000 * done / total))
        self._refresh()

    def _refresh(self):
        elapsed = time.monotonic() - self.started if self.started is not None else 0.0
        stage = "Cancelling; finishing active files" if self.cancel_requested else self.stage
        amount = f" · {self.done:,}/{self.total:,}" if self.total else ""
        self.label.setText(f"{stage}{amount} · {elapsed:.1f} s")

    def cancelling(self):
        self.cancel_requested = True
        self.cancel_button.setEnabled(False)
        self._refresh()

    def finish(self, state):
        self.timer.stop()
        self.cancel_requested = False
        self.stage = state
        self.cancel_button.hide()
        self.bar.hide()
        self._refresh()


class ResultsPanel(QtWidgets.QWidget):
    """Fitted and derived numbers as a compact read-out, copyable as TSV.

    Values use equal-width digits so they do not shift between shots, and
    can be selected with the mouse; Copy puts "name<TAB>value" lines on the
    clipboard for a lab notebook or spreadsheet.
    """

    def __init__(self, title="Results", placeholder="", parent=None):
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        header = QtWidgets.QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.addWidget(_section_label(title))
        # Shown when the inputs changed after these values were calculated.
        self.stale_note = _secondary(QtWidgets.QLabel("outdated"))
        stale_font = QtGui.QFont(self.stale_note.font())
        stale_font.setItalic(True)
        self.stale_note.setFont(stale_font)
        self.stale_note.hide()
        header.addWidget(self.stale_note)
        # A quiet text link right after the title, so it stays next to the
        # values it copies however wide the panel is.
        self.copy_button = _link_button("Copy", "Copy these values as tab-separated text")
        self.copy_button.clicked.connect(self.copy)
        header.addWidget(self.copy_button)
        header.addStretch(1)
        layout.addLayout(header)
        self.placeholder = _secondary_label(placeholder)
        layout.addWidget(self.placeholder)
        self.grid_widget = QtWidgets.QWidget()
        self.grid = QtWidgets.QGridLayout(self.grid_widget)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(10)
        self.grid.setVerticalSpacing(3)
        self.grid.setColumnStretch(1, 1)
        layout.addWidget(self.grid_widget)
        self._rows = []
        self._all_stale = False
        self._stale_names = frozenset()
        self._stale_tip = ""
        self.set_rows(())

    def set_rows(self, rows):
        """Show ``(name, value_text)`` pairs; an empty list shows the placeholder."""

        self._rows = [(str(name), str(value)) for name, value in rows]
        # Labels are reused rather than deleted: deferred deletion would leave
        # the old text drawn under the new one until the next event loop pass.
        labels = getattr(self, "_labels", [])
        value_font = _tabular_digits(QtGui.QFont(self.font()))
        while len(labels) < len(self._rows):
            row = len(labels)
            name_label = _secondary(QtWidgets.QLabel())
            value_label = QtWidgets.QLabel()
            value_label.setFont(value_font)
            value_label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
            self.grid.addWidget(name_label, row, 0)
            self.grid.addWidget(value_label, row, 1)
            labels.append((name_label, value_label))
        self._labels = labels
        for index, (name_label, value_label) in enumerate(labels):
            shown = index < len(self._rows)
            if shown:
                name_label.setText(self._rows[index][0])
                value_label.setText(self._rows[index][1])
            name_label.setVisible(shown)
            value_label.setVisible(shown)
        self.placeholder.setVisible(not self._rows and bool(self.placeholder.text()))
        self.grid_widget.setVisible(bool(self._rows))
        self.copy_button.setEnabled(bool(self._rows))
        self._apply_stale()

    def rows(self):
        return list(self._rows)

    def set_stale(self, stale, note="The inputs changed after these values were calculated."):
        """Mark every row (True), no row (False) or the named rows as outdated.

        Outdated values are drawn in italic secondary text, the header says
        "outdated", and Copy adds an "outdated" column to those rows, so an
        old number cannot pass for a current one in a notebook.
        """

        if stale is True:
            self._all_stale, self._stale_names = True, frozenset()
        elif not stale:
            self._all_stale, self._stale_names = False, frozenset()
        else:
            self._all_stale, self._stale_names = False, frozenset(stale)
        self._stale_tip = str(note)
        self._apply_stale()

    def is_stale(self, name):
        return self._all_stale or name in self._stale_names

    def stale_rows(self):
        return [name for name, _value in self._rows if self.is_stale(name)]

    def _apply_stale(self):
        any_stale = False
        for index, (_name_label, value_label) in enumerate(getattr(self, "_labels", [])):
            stale = index < len(self._rows) and self.is_stale(self._rows[index][0])
            any_stale = any_stale or stale
            if getattr(value_label, "_shown_stale", None) == stale:
                continue
            value_label._shown_stale = stale
            if not hasattr(value_label, "_current_palette"):
                value_label._current_palette = QtGui.QPalette(value_label.palette())
            palette = QtGui.QPalette(value_label._current_palette)
            if stale:
                colour = _secondary_text_color(palette)
                for group in (QtGui.QPalette.ColorGroup.Active, QtGui.QPalette.ColorGroup.Inactive):
                    palette.setColor(group, QtGui.QPalette.ColorRole.WindowText, colour)
            value_label.setPalette(palette)
            font = QtGui.QFont(value_label.font())
            font.setItalic(stale)
            value_label.setFont(font)
        for _name_label, value_label in getattr(self, "_labels", []):
            value_label.setToolTip(self._stale_tip if getattr(value_label, "_shown_stale", False) else "")
        self.stale_note.setVisible(any_stale)
        self.stale_note.setToolTip(self._stale_tip if any_stale else "")

    def as_tsv(self):
        return "".join(
            f"{name}\t{value}\toutdated\n" if self.is_stale(name) else f"{name}\t{value}\n"
            for name, value in self._rows
        )

    def copy(self):
        QtWidgets.QApplication.clipboard().setText(self.as_tsv())


class PathHistoryComboBox(QtWidgets.QComboBox):
    """Editable data path with a bounded most-recently-used dropdown."""

    def __init__(self, current_path="", history=(), parent=None):
        super().__init__(parent)
        self.setEditable(True)
        # Long data paths elide in the middle instead of clipping a glyph.
        self.setLineEdit(ElidedPathEdit(self))
        self.setInsertPolicy(QtWidgets.QComboBox.InsertPolicy.NoInsert)
        if not isinstance(history, (list, tuple)):
            history = ()
        recent = []
        for path in (current_path, *history):
            path = str(path).strip()
            if path and path not in recent:
                recent.append(path)
        self.addItems(recent[:5])
        self.setEditText(str(current_path))

    def text(self):
        return self.currentText()

    def setText(self, text):
        self.remember(text)

    def remember(self, path):
        path = str(path).strip()
        if not path:
            return
        existing = self.findText(path, QtCore.Qt.MatchFlag.MatchExactly)
        if existing >= 0:
            self.removeItem(existing)
        self.insertItem(0, path)
        while self.count() > 5:
            self.removeItem(self.count() - 1)
        self.setCurrentIndex(0)

    def recent_paths(self):
        current = self.currentText().strip()
        if current:
            self.remember(current)
        return [self.itemText(index) for index in range(min(5, self.count()))]


class ExportToolbar(NavigationToolbar2QT):
    """Qt Matplotlib toolbar with vector-first export defaults."""

    def __init__(self, canvas, parent, default_name="figure.svg", directory=APP_DIR):
        super().__init__(canvas, parent)
        self.default_name = default_name
        self.directory = Path(directory)
        # Qt can otherwise scale the stock toolbar to very large macOS icon
        # metrics, consuming a substantial fraction of the analysis panel.
        # Flat and small: the toolbar is a utility, not part of the figure.
        self.setIconSize(QtCore.QSize(16, 16))
        self.setMaximumHeight(30)
        self.setStyleSheet(
            "QToolBar { spacing: 2px; padding: 0px; border: none; background: transparent; }"
        )

    def save_figure(self, *args):
        suggested = self.directory / self.default_name
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save figure",
            str(suggested),
            "Editable SVG (*.svg);;Vector PDF (*.pdf);;PNG image (*.png);;All files (*)",
        )
        if path:
            save_publication_figure(self.canvas.figure, path)


def publication_size(figure):
    """Width and height (inches) of a saved figure: a journal column, not the window.

    Pages set ``figure.export_size_in``; otherwise one or two panels get a
    single column (89 mm) and more panels a double column (183 mm), with the
    on-screen aspect ratio kept within 0.45-1.0.
    """

    size = getattr(figure, "export_size_in", None)
    if size is not None:
        return float(size[0]), float(size[1])
    panels = {
        tuple(np.round(axis.get_position(original=True).bounds, 3))
        for axis in figure.axes if not hasattr(axis, "_colorbar")
    }
    width = SINGLE_COLUMN_IN if len(panels) <= 2 else DOUBLE_COLUMN_IN
    screen_width, screen_height = figure.get_size_inches()
    aspect = min(max(screen_height / screen_width, 0.45), 1.0)
    return width, width * aspect


def save_publication_figure(figure, path):
    """Save at journal-column size with the export-only decorations added.

    The figure is laid out again at its print size, so the 9-pt labels are 9 pt
    in the manuscript whatever the window size was; the screen layout is
    restored afterwards. Pages register ``figure.export_panel_labels =
    [(axes, "a"), ...]``; the letters belong in a manuscript figure but not on
    the interactive screen.
    """

    added = [add_panel_label(axis, label) for axis, label in getattr(figure, "export_panel_labels", ())]
    screen_size = figure.get_size_inches().copy()
    screen_engine = figure.get_layout_engine()
    # A plot panel freezes its layout after drawing and keeps the engine aside.
    layout = screen_engine or getattr(figure, "_export_layout_engine", None)
    try:
        figure.set_size_inches(*publication_size(figure), forward=False)
        if layout is not None:
            figure.set_layout_engine(layout)
        figure.savefig(path, dpi=600)
    finally:
        for text in added:
            text.remove()
        figure.set_size_inches(*screen_size, forward=False)
        if layout is not None:
            figure.set_layout_engine(layout)
            figure.canvas.draw()  # lay the screen figure out again at its own size
            figure.set_layout_engine(screen_engine)


class PlotPanel(QtWidgets.QWidget):
    """Reusable high-DPI-aware Qt figure host."""

    def __init__(self, parent=None, *, preserve_aspect=False, centered=False, maximum_width=None):
        super().__init__(parent)
        self.setMinimumSize(320, 320)
        self.layout = QtWidgets.QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)
        self.layout.setSpacing(3)
        self.canvas = None
        self.toolbar = None
        self.preserve_aspect = preserve_aspect
        self.centered = centered
        self.maximum_width = maximum_width
        self.figure_aspect = None
        self._layout_freeze_cid = None
        self._saved_layout_engine = None
        self._relayout_pending = False
        self._resize_timer = QtCore.QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.setInterval(140)
        self._resize_timer.timeout.connect(self._relayout)
        # Floats over the plot's top-right corner while the figure no longer
        # matches the inputs. A Qt label, not a Matplotlib artist: it survives
        # figure rebuilds and never reaches an exported file.
        self.stale_badge = QtWidgets.QLabel(self)
        self.stale_badge.setObjectName("staleBadge")
        self.stale_badge.setStyleSheet(
            "QLabel#staleBadge { background-color: rgba(255, 255, 255, 0.94); color: #3c3c3c; "
            "border: 1px solid #767676; border-left: 3px solid #767676; border-radius: 3px; "
            "padding: 2px 6px; }"
        )
        self.stale_badge.hide()
        self._stale = False
        self._footer = None

    def set_footer(self, widget):
        """Keep ``widget`` (the plot's read-out) directly under the toolbar.

        With a fixed-aspect figure the spare height goes below the footer,
        so the numbers stay next to the profiles they describe.
        """

        self._footer = widget
        self.layout.addWidget(widget)

    def set_stale(self, stale, text="Outdated: inputs changed"):
        """Show or hide the outdated badge over the plot."""

        self._stale = bool(stale)
        self.stale_badge.setText(str(text))
        self.stale_badge.adjustSize()
        self.stale_badge.setVisible(self._stale and self.canvas is not None)
        self._place_stale_badge()

    def _place_stale_badge(self):
        badge = self.stale_badge
        try:
            if badge.isHidden() or self.canvas is None:
                return
        except RuntimeError:
            # A queued placement can arrive after the panel was destroyed.
            return
        area = self.canvas.geometry()
        badge.move(max(area.left(), area.right() - badge.width() - 8), area.top() + 6)
        badge.raise_()

    def _fit_canvas_to_figure(self):
        """Fit the canvas without changing the Matplotlib figure aspect ratio."""

        if self.canvas is None:
            return
        if not self.preserve_aspect:
            return
        toolbar_height = self.toolbar.sizeHint().height() if self.toolbar is not None else 0
        footer_height = 0
        if self._footer is not None:
            footer_height = self._footer.sizeHint().height() + self.layout.spacing()
        available_width = max(1, self.width())
        available_height = max(1, self.height() - toolbar_height - footer_height - self.layout.spacing())
        aspect = self.figure_aspect
        width = min(available_width, int(available_height * aspect))
        if self.maximum_width is not None:
            width = min(width, self.maximum_width)
        height = max(1, int(round(width / aspect)))
        self.canvas.setFixedSize(width, height)
        if self.toolbar is not None:
            self.toolbar.setFixedWidth(width)
        if self._footer is not None:
            self._footer.setFixedWidth(width)
        self.canvas.updateGeometry()
        self.layout.invalidate()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_canvas_to_figure()
        QtCore.QTimer.singleShot(0, self._place_stale_badge)
        if self._saved_layout_engine is not None and self.canvas.figure.get_layout_engine() is None:
            self._relayout_pending = True
            if self.isVisible():
                self._resize_timer.start()

    def showEvent(self, event):
        super().showEvent(event)
        if self._relayout_pending:
            self._resize_timer.start()

    def _relayout(self):
        if self.canvas is None or not self.isVisible() or self._saved_layout_engine is None:
            return
        self._relayout_pending = False
        self.canvas.figure.set_layout_engine(self._saved_layout_engine)
        self._freeze_layout_after_next_draw()
        self.canvas.draw_idle()

    def _freeze_layout_after_next_draw(self):
        if self.canvas is None:
            return
        canvas = self.canvas
        engine = canvas.figure.get_layout_engine()
        if engine is not None:
            self._saved_layout_engine = engine
            canvas.figure._export_layout_engine = engine
        if self._layout_freeze_cid is not None:
            canvas.mpl_disconnect(self._layout_freeze_cid)

        def freeze_layout(_event):
            figure = getattr(canvas, "figure", None)
            if figure is not None:
                figure.set_layout_engine(None)
                self._relayout_pending = False
                self._resize_timer.stop()
            canvas.mpl_disconnect(connection_id)
            if (
                self.canvas is canvas
                and self._layout_freeze_cid == connection_id
            ):
                self._layout_freeze_cid = None

        connection_id = canvas.mpl_connect(
            "draw_event", freeze_layout,
        )
        self._layout_freeze_cid = connection_id

    def set_figure(self, figure, *, name="figure.svg", directory=APP_DIR,
                   draw=True, freeze_layout=False):
        if self.canvas is not None and self.canvas.figure is figure:
            self.figure_aspect = float(
                figure.get_figwidth() / figure.get_figheight()
            )
            self.toolbar.default_name = name
            self.toolbar.directory = Path(directory)
            if freeze_layout:
                self._freeze_layout_after_next_draw()
            if draw:
                self.canvas.draw_idle()
            return self.canvas
        if self.canvas is not None:
            plt.close(self.canvas.figure)
        if self._footer is not None:
            self.layout.removeWidget(self._footer)  # kept, not deleted
        _clear_layout(self.layout)
        self._layout_freeze_cid = None
        self._resize_timer.stop()
        self._saved_layout_engine = None
        self._relayout_pending = False
        self.figure_aspect = float(figure.get_figwidth() / figure.get_figheight())
        self.canvas = FigureCanvasQTAgg(figure)
        policy = QtWidgets.QSizePolicy.Policy.Fixed if self.preserve_aspect else QtWidgets.QSizePolicy.Policy.Expanding
        self.canvas.setSizePolicy(policy, policy)
        self.toolbar = ExportToolbar(self.canvas, self, name, directory)
        alignment = QtCore.Qt.AlignmentFlag.AlignHCenter if self.centered else QtCore.Qt.Alignment()
        # A fixed-aspect canvas keeps its toolbar directly underneath; the
        # spare height goes below both instead of between them.
        self.layout.addWidget(self.canvas, 0 if self.preserve_aspect else 1, alignment)
        self.layout.addWidget(self.toolbar, 0, alignment)
        if self._footer is not None:
            self.layout.addWidget(self._footer, 0, alignment)
        if self.preserve_aspect:
            self.layout.addStretch(1)
        if self.preserve_aspect:
            QtCore.QTimer.singleShot(0, self._fit_canvas_to_figure)
        if freeze_layout:
            self._freeze_layout_after_next_draw()
        if draw:
            self.canvas.draw_idle()
        self.stale_badge.setVisible(self._stale)
        QtCore.QTimer.singleShot(0, self._place_stale_badge)
        return self.canvas


class FigureWindow(QtWidgets.QMainWindow):
    """One-off figure window; closing it frees the window and its figure."""

    def __init__(self, title, figure, name, directory, parent=None):
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setWindowTitle(title)
        self.resize(1000, 760)
        self.figure = figure
        panel = PlotPanel(self)
        panel.set_figure(figure, name=name, directory=directory)
        self.setCentralWidget(panel)

    def closeEvent(self, event):
        # pyplot keeps every figure it created until it is explicitly closed.
        plt.close(self.figure)
        super().closeEvent(event)


def _display_decimal(value, decimals):
    """``value`` rounded for display, without a minus sign on zero ("-0.00")."""

    return f"{round(float(value), decimals) + 0.0:.{decimals}f}"


class _GLWindow(QtWidgets.QMainWindow):
    """Reusable OpenGL window: header, 3-D view with floor grid, axis lines, labels and colour legend."""

    def __init__(self, feature, parent=None):
        if pg is None or gl is None:
            raise RuntimeError(
                f"{feature} requires pyqtgraph and PyOpenGL. Reinstall the application dependencies."
            )
        super().__init__(parent)
        # Closing hides the window so the next request reuses its OpenGL
        # context; a new context per click can render blank on macOS with
        # pyqtgraph/PyOpenGL.
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self.resize(1000, 760)
        central = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(5)

        self.header = QtWidgets.QLabel()
        self.header.setStyleSheet("font-weight: 600; padding: 2px;")
        layout.addWidget(self.header)

        self.view = gl.GLViewWidget()
        self.view.setBackgroundColor("w")
        layout.addWidget(self.view, 1)

        self.footer = _secondary(QtWidgets.QLabel())
        self.footer.setStyleSheet("padding: 2px;")
        layout.addWidget(self.footer)
        self.setCentralWidget(central)
        self.colour_map = pg.colormap.get("viridis")

    def _add_axes(self, labels, legend_label):
        """Add the frame items after the data item, so the data draws first."""

        self.grid = gl.GLGridItem(color=(80, 80, 80, 55))
        self.view.addItem(self.grid)
        # pyqtgraph draws lines "additive" by default: dark lines on the white
        # background then add up to white and vanish.
        self.axis_lines = gl.GLLinePlotItem(
            pos=np.zeros((6, 3), dtype=np.float32),
            color=(0.15, 0.15, 0.15, 0.9), width=1.4,
            mode="lines", antialias=True, glOptions="translucent",
        )
        self.view.addItem(self.axis_lines)
        # The same type as the colour legend beside it.
        label_font = QtGui.QFont(QtWidgets.QApplication.font())
        self.axis_labels = [
            gl.GLTextItem(pos=(0.0, 0.0, 0.0), text=text, color=PALETTE["dark"], font=label_font)
            for text in labels
        ]
        for label in self.axis_labels:
            self.view.addItem(label)
        self.legend = gl.GLGradientLegendItem(
            pos=(18, 55), size=(16, 180), gradient=self.colour_map,
            labels={legend_label: 1.0}, fontColor=PALETTE["dark"],
        )
        self.view.addItem(self.legend)

    def _update_axes(self, lower, upper, grid_size, grid_offset, texts=None):
        """Floor grid, three axes from ``lower`` along x, y, z to ``upper``, and their labels."""

        x_min, y_min, z_min = lower
        x_max, y_max, z_max = upper
        self.grid.setSize(x=grid_size[0], y=grid_size[1], z=1.0)
        self.grid.setSpacing(x=grid_size[0] / 8.0, y=grid_size[1] / 8.0, z=1.0)
        self.grid.resetTransform()
        self.grid.translate(*grid_offset)
        origin = np.array([x_min, y_min, z_min], dtype=np.float32)
        axes = np.array([
            origin, [x_max, y_min, z_min],
            origin, [x_min, y_max, z_min],
            origin, [x_min, y_min, z_max],
        ], dtype=np.float32)
        self.axis_lines.setData(
            pos=axes, color=(0.15, 0.15, 0.15, 0.9), width=1.4,
            mode="lines", antialias=True,
        )
        positions = ((x_max, y_min, z_min), (x_min, y_max, z_min), (x_min, y_min, z_max))
        for index, (label, position) in enumerate(zip(self.axis_labels, positions)):
            if texts is None:
                label.setData(pos=position)
            else:
                label.setData(text=texts[index], pos=position)


class PointCloudWindow(_GLWindow):
    """GPU-rendered sampled event cloud in the processed t-u-v selection."""

    def __init__(self, points_tuv, total_event_count, parent=None):
        super().__init__("Show 3D", parent)
        self.setWindowTitle("3D event point cloud")
        self.scatter = gl.GLScatterPlotItem(
            pos=np.zeros((1, 3), dtype=np.float32),
            color=np.zeros((1, 4), dtype=np.float32),
            size=2.2,
            pxMode=True,
            glOptions="translucent",
        )
        self.view.addItem(self.scatter)
        self._add_axes(("u (mm)", "v (mm)", "arrival time"), "arrival time")
        self.set_point_cloud_data(points_tuv, total_event_count)

    def set_point_cloud_data(self, points_tuv, total_event_count):
        """Update a sample without replacing the macOS OpenGL context."""

        points_tuv = np.asarray(points_tuv, dtype=np.float32)
        if points_tuv.ndim != 2 or points_tuv.shape[1] != 3 or points_tuv.shape[0] == 0:
            raise ValueError("No sampled t-u-v events are available; reload XY data first.")

        sample_count = points_tuv.shape[0]
        self.footer.setText(
            f"GPU rendering · deterministic uniform sample: {sample_count:,} of "
            f"{int(total_event_count):,} selected events · drag to rotate · wheel to zoom"
        )
        time_ms = points_tuv[:, 0].astype(np.float64) * 1e3
        u_mm = points_tuv[:, 1].astype(np.float64) * 1e3
        v_mm = points_tuv[:, 2].astype(np.float64) * 1e3
        t_min, t_max = float(time_ms.min()), float(time_ms.max())
        u_min, u_max = float(u_mm.min()), float(u_mm.max())
        v_min, v_max = float(v_mm.min()), float(v_mm.max())
        self.header.setText(
            f"Accepted-event point cloud · u [{u_min:.1f}, {u_max:.1f}] mm · "
            f"v [{v_min:.1f}, {v_max:.1f}] mm · "
            f"arrival time [{t_min:.1f}, {t_max:.1f}] ms (colour)"
        )
        t_span = max(t_max - t_min, np.finfo(float).eps)
        u_span = max(u_max - u_min, np.finfo(float).eps)
        v_span = max(v_max - v_min, np.finfo(float).eps)
        spatial_span = max(u_span, v_span)
        z_scale = spatial_span / t_span

        positions = np.column_stack((
            u_mm - 0.5 * (u_min + u_max),
            v_mm - 0.5 * (v_min + v_max),
            (time_ms - 0.5 * (t_min + t_max)) * z_scale,
        )).astype(np.float32)
        normalized_time = np.clip((time_ms - t_min) / t_span, 0.0, 1.0)
        colours = self.colour_map.map(normalized_time, mode="float").astype(np.float32)
        colours[:, 3] = 0.62
        self.scatter.setData(
            pos=positions, color=colours, size=2.2, pxMode=True,
        )

        lower = tuple(float(value) for value in positions.min(axis=0))
        upper = tuple(float(value) for value in positions.max(axis=0))
        self._update_axes(lower, upper, (u_span, v_span), (0.0, 0.0, lower[2]))
        self.legend.setData(
            gradient=self.colour_map,
            labels={f"{t_max:.1f} ms": 1.0, f"{t_min:.1f} ms": 0.0},
        )
        self.view.setCameraPosition(
            distance=2.25 * max(spatial_span, upper[2] - lower[2]),
            elevation=22,
            azimuth=35,
        )


class PotentialSurfaceWindow(_GLWindow):
    """Reusable OpenGL surface for one laboratory-coordinate ODT plane."""

    def __init__(self, first_m, second_m, potential_K, plane, parent=None):
        super().__init__("Show 3D Potential", parent)
        dummy_axis = np.array([-1.0, 1.0], dtype=np.float32)
        dummy_height = np.zeros((2, 2), dtype=np.float32)
        # pyqtgraph 0.14 documents a 3-D colour grid but its MeshData path
        # requires the same colours flattened in vertex order at draw time.
        dummy_colours = np.ones((4, 4), dtype=np.float32)
        self.surface = gl.GLSurfacePlotItem(
            x=dummy_axis, y=dummy_axis, z=dummy_height, colors=dummy_colours,
            smooth=False, computeNormals=False, shader=None, glOptions="opaque",
        )
        self.view.addItem(self.surface)
        self._add_axes(("", "", ""), "U/kB (µK)")
        self.set_surface_data(first_m, second_m, potential_K, plane)

    def set_surface_data(self, first_m, second_m, potential_K, plane):
        """Update the GPU mesh without replacing its OpenGL context."""

        plane = str(plane).lower()
        if plane not in {"xy", "xz", "yz"}:
            raise ValueError("potential plane must be 'xy', 'xz', or 'yz'")
        first_um = np.asarray(first_m, dtype=float) * 1e6
        second_um = np.asarray(second_m, dtype=float) * 1e6
        potential_uK = np.asarray(potential_K, dtype=float) * 1e6
        expected_shape = (second_um.size, first_um.size)
        if first_um.ndim != 1 or second_um.ndim != 1 or potential_uK.shape != expected_shape:
            raise ValueError(
                "GPU potential surface needs two coordinate arrays and a matching 2-D grid"
            )
        if first_um.size < 2 or second_um.size < 2 or not all(
            np.all(np.isfinite(values)) for values in (first_um, second_um, potential_uK)
        ):
            raise ValueError("GPU potential surface coordinates and values must be finite")

        first_min, first_max = float(first_um[0]), float(first_um[-1])
        second_min, second_max = float(second_um[0]), float(second_um[-1])
        potential_min = float(np.min(potential_uK))
        potential_max = float(np.max(potential_uK))
        potential_span = max(potential_max - potential_min, np.finfo(float).eps)
        normalized = np.clip((potential_uK - potential_min) / potential_span, 0.0, 1.0)
        colours = self.colour_map.map(normalized, mode="float").astype(np.float32)
        colours[..., 3] = 1.0

        first_span = max(first_max - first_min, np.finfo(float).eps)
        second_span = max(second_max - second_min, np.finfo(float).eps)
        # Draw the depth at half the larger in-plane span whatever the trap
        # depth: 1 µK as 1 µm made shallow traps flat and deep ones spikes.
        # Display only; the header and legend give U/kB in µK.
        self.z_scale = (0.5 * max(first_span, second_span) / potential_span
                        if potential_max > potential_min else 1.0)
        z_min, z_max = potential_min * self.z_scale, potential_max * self.z_scale

        # GLSurfacePlotItem indexes z as (len(x), len(y)); the physical model
        # returns image-style (len(y), len(x)), hence the explicit transpose.
        self.surface.setData(
            x=first_um.astype(np.float32),
            y=second_um.astype(np.float32),
            z=(potential_uK.T * self.z_scale).astype(np.float32),
            colors=np.transpose(colours, (1, 0, 2)).reshape(-1, 4),
        )

        first_axis, second_axis = plane
        omitted_axis = ({"x", "y", "z"} - set(plane)).pop()
        # A rectangle along the rim (U = max, just above it so the lines are
        # not hidden in the surface) and the U axis dropping from the corner
        # nearest the initial camera (azimuth 35°, from +x +y) to the bottom of
        # the well. The floor grid at the well bottom is 1.5 times the footprint,
        # so it shows around the opaque surface.
        rim = z_max + 0.01 * (z_max - z_min)
        self.grid.setSize(x=1.5 * first_span, y=1.5 * second_span, z=1.0)
        self.grid.setSpacing(x=first_span / 4.0, y=second_span / 4.0, z=1.0)
        self.grid.resetTransform()
        self.grid.translate(0.5 * (first_min + first_max), 0.5 * (second_min + second_max), z_min)
        corners = [(first_min, second_min), (first_max, second_min), (first_max, second_max),
                   (first_min, second_max)]
        frame = []
        for start, end in zip(corners, corners[1:] + corners[:1]):
            frame += [(*start, rim), (*end, rim)]
        frame += [(first_max, second_max, rim), (first_max, second_max, z_min)]
        self.axis_lines.setData(pos=np.array(frame, dtype=np.float32), color=(0.15, 0.15, 0.15, 0.9),
                                width=1.4, mode="lines", antialias=True)
        for label, text, position in zip(
            self.axis_labels,
            (f"{first_axis} (µm)", f"{second_axis} (µm)", "U/kB (µK)"),
            ((first_max, second_min, rim), (first_min, second_max, rim),
             (first_max, second_max, z_min)),
        ):
            label.setData(text=text, pos=position)

        self.setWindowTitle(f"ODT {plane} potential — GPU")
        self.header.setText(
            f"{plane} plane · {omitted_axis}=0 · "
            f"{first_axis} [{_display_decimal(first_min, 1)}, {_display_decimal(first_max, 1)}] µm · "
            f"{second_axis} [{_display_decimal(second_min, 1)}, {_display_decimal(second_max, 1)}] µm · "
            f"U/kB [{_display_decimal(potential_min, 2)}, {_display_decimal(potential_max, 2)}] µK"
        )
        self.footer.setText(
            f"GPU OpenGL · {first_um.size}×{second_um.size} vertices · "
            f"depth drawn at 1 µK = {self.z_scale:.3g} µm · drag to rotate · wheel to zoom"
        )
        self.legend.setData(
            gradient=self.colour_map,
            labels={f"{_display_decimal(potential_max, 1)} µK": 1.0,
                    f"{_display_decimal(potential_min, 1)} µK": 0.0},
        )
        self.view.setCameraPosition(
            pos=QtGui.QVector3D(
                0.5 * (first_min + first_max),
                0.5 * (second_min + second_max),
                0.5 * (z_min + z_max),
            ),
            distance=2.15 * max(first_span, second_span, z_max - z_min),
            elevation=24,
            azimuth=35,
        )
        self.view.update()
