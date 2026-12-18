"""Shared UI constants and small presentation helpers."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from .gui_runtime import QtCore, QtGui, QtWidgets
from pathlib import Path
from . import __version__
from .plot_style import PALETTE
import math


class NumericEntry(QtWidgets.QLineEdit):
    """Scientific-notation input with local, non-modal validation feedback."""

    def __init__(self, value, *, integer=False):
        super().__init__(str(value))
        self.integer = integer
        validator = QtGui.QIntValidator(1, 2_147_483_647, self) if integer else QtGui.QDoubleValidator(self)
        locale = QtCore.QLocale.c()
        locale.setNumberOptions(locale.numberOptions() | QtCore.QLocale.NumberOption.RejectGroupSeparator)
        validator.setLocale(locale)
        if not integer:
            validator.setNotation(QtGui.QDoubleValidator.Notation.ScientificNotation)
        self.setValidator(validator)
        self.setStyleSheet('QLineEdit[invalid="true"] { border: 1px solid #ba3333; }')
        self.textChanged.connect(self._check_number)
        self.editingFinished.connect(self._check_number)

    def _check_number(self, *_args):
        shown = QtWidgets.QLineEdit.text(self)
        state = self.validator().validate(shown, 0)[0]
        invalid = state == QtGui.QValidator.State.Invalid
        if not self.hasFocus():
            try:
                invalid = invalid or not math.isfinite(float(shown))
            except ValueError:
                invalid = True
        if invalid and not self.property("invalid"):
            self._normal_tooltip = self.toolTip()
        self.setProperty("invalid", invalid)
        self.style().unpolish(self)
        self.style().polish(self)
        message = "Enter a positive whole-number bin count." if self.integer else "Enter a finite number, for example 1e-4."
        self.setStatusTip(message if invalid else "")
        self.setToolTip(message if invalid else getattr(self, "_normal_tooltip", self.toolTip()))


#: Display units and their power-of-ten factor relative to the SI value.
UNIT_EXPONENTS = {"s": 0, "ms": 3, "µs": 6, "m": 0, "mm": 3, "µm": 6, "K": 0, "µK": 6}


def _plain_decimal(value):
    """Fixed-point text of a Decimal without exponent or trailing zeros."""

    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def shift_decimal_text(text, exponent):
    """Multiply a decimal string by 10**exponent without binary rounding.

    ``100 * 1e-6`` is ``9.999999999999999e-05`` in binary floating point, not
    ``1e-4``; shifting the decimal exponent keeps the exact typed value.
    """

    value = Decimal(str(text).strip())
    if not value.is_finite():
        raise InvalidOperation(text)
    return value.scaleb(exponent)


class UnitEntry(NumericEntry):
    """Number shown in a convenient unit but read and written in SI.

    ``text()`` and ``setText()`` keep speaking SI strings, so settings,
    provenance and every numerical caller are unchanged; only the visible text
    is scaled. The SI value is recovered by decimal exponent shifting, so a
    displayed ``100`` µs is exactly the double ``float("1e-4")``. An unedited
    field returns the original SI string unchanged.
    """

    def __init__(self, si_value, unit):
        super().__init__("")
        self.unit = unit
        self.exponent = UNIT_EXPONENTS[unit]
        self._si_cache = None
        self.setText(si_value)

    def display_text(self):
        return QtWidgets.QLineEdit.text(self)

    def text(self):
        shown = self.display_text()
        if self._si_cache is not None and self._si_cache[0] == shown:
            return self._si_cache[1]
        try:
            return repr(float(str(shift_decimal_text(shown, -self.exponent))))
        except (InvalidOperation, ValueError):
            # Leave invalid input for the caller's own float() error message.
            return shown

    def setText(self, si_text):
        si_text = str(si_text)
        try:
            shown = _plain_decimal(shift_decimal_text(si_text, self.exponent))
        except (InvalidOperation, ValueError):
            shown, si_text = si_text, None
        self._si_cache = None if si_text is None else (shown, si_text)
        super().setText(shown)
        self.setCursorPosition(0)  # a long value shows its leading digits

    def set_display_value(self, value, digits=6):
        """Show a value already expressed in the display unit (plot selections)."""

        self._si_cache = None
        super().setText(f"{float(value):.{digits}g}")
        self.setCursorPosition(0)

    def set_unit(self, unit):
        """Change the display unit while keeping the SI value."""

        si_text = self.text()
        self.unit = unit
        self.exponent = UNIT_EXPONENTS[unit]
        self.setText(si_text)
        label = getattr(self, "label_widget", None)
        if label is not None and getattr(self, "base_label", None):
            label.setText(f"{self.base_label} ({unit})")


class AxisEntry(QtWidgets.QComboBox):
    """Named analysis axes with the existing persisted numeric values."""

    textChanged = QtCore.Signal(str)

    def __init__(self, value):
        super().__init__()
        for index, axis in enumerate(("t", "u", "v")):
            self.addItem(axis, str(index))
        self.setText(str(value))
        self.currentIndexChanged.connect(lambda _index: self.textChanged.emit(self.text()))

    def text(self):
        return str(self.currentData())

    def setText(self, value):
        self.setCurrentIndex(max(0, self.findData(str(value))))


APP_DIR = Path.home()
VERSION = f"UltraCold Analyst v{__version__}"

def _entry(grid, label, value, row, field, *, width=92, axis=False, integer=False, unit=None):
    """Add one labelled line edit to a two-column-per-field grid.

    With ``unit`` the field shows that unit (label "name (unit)") while its
    ``text()`` stays the SI value; see :class:`UnitEntry`.
    """

    label_widget = QtWidgets.QLabel(f"{label} ({unit})" if unit else label)
    if unit:
        edit = UnitEntry(value, unit)
        edit.base_label = label
    elif axis:
        edit = AxisEntry(value)
    else:
        try:
            float(value)
        except (ValueError, TypeError):
            edit = QtWidgets.QLineEdit(str(value))
        else:
            edit = NumericEntry(value, integer=integer)
    edit.setMinimumWidth(min(width, 54))
    edit.setMaximumWidth(width)
    edit.setAccessibleName(label)
    edit.label_widget = label_widget
    grid.addWidget(label_widget, row, 2 * field)
    grid.addWidget(edit, row, 2 * field + 1)
    return edit


def _grid_widget():
    widget = QtWidgets.QWidget()
    grid = QtWidgets.QGridLayout(widget)
    grid.setContentsMargins(0, 0, 0, 0)
    grid.setHorizontalSpacing(6)
    grid.setVerticalSpacing(5)
    return widget, grid


def _field_grid(fields, defaults, rows, *, default="", integer=(), axis=()):
    """Grid of ``_entry`` fields; each row holds ``(key, label, unit)`` items."""

    widget, grid = _grid_widget()
    for row, items in enumerate(rows):
        for column, (key, label, unit) in enumerate(items):
            fields[key] = _entry(grid, label, defaults.get(key, default), row, column, width=80,
                                 axis=key in axis, integer=key in integer, unit=unit)
    return widget


def _text_input_fields(fields, defaults, delimiter_key):
    """Column-order and delimiter inputs for text event files."""

    return _field_grid(fields, defaults, [
        (("order", "Column order", None),), ((delimiter_key, "Delimiter", None),),
    ])


def _compact_grid(group, grid):
    """Keep a parameter group at its content width instead of spreading columns."""

    grid.setContentsMargins(8, 6, 8, 8)
    grid.setHorizontalSpacing(8)
    grid.setVerticalSpacing(5)
    group.setSizePolicy(
        QtWidgets.QSizePolicy.Policy.Maximum,
        QtWidgets.QSizePolicy.Policy.Fixed,
    )


class _ScrollContent(QtWidgets.QWidget):
    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        # Plot pages must not feed a canvas's last drawn size back into the
        # scroll area's preferred height on every resize.
        return max(self.minimumSizeHint().height(), self.layout().minimumHeightForWidth(width))


def _scrolling_layout(page, *, plot_page=False):
    """Reserve native form heights; use bounded size hints only for plot pages."""
    outer = QtWidgets.QVBoxLayout(page)
    outer.setContentsMargins(0, 0, 0, 0)
    page.scroll_area = QtWidgets.QScrollArea(page)
    page.scroll_area.setWidgetResizable(True)
    page.scroll_area.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
    # Native group-box/form layouts need their full height-for-width, including
    # title margins and wrapped labels. A plot's compact hint is not valid for
    # these pages and can make adjacent pipeline sections overlap on macOS.
    content = _ScrollContent() if plot_page else QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(content)
    layout.setSizeConstraint(QtWidgets.QLayout.SizeConstraint.SetMinimumSize)
    page.scroll_area.setWidget(content)
    outer.addWidget(page.scroll_area)
    return layout


SIDEBAR_MIN_WIDTH = 290
SIDEBAR_DEFAULT_WIDTH = 320


def _sidebar_layout(page, *, default_width=SIDEBAR_DEFAULT_WIDTH, min_width=SIDEBAR_MIN_WIDTH):
    """Parameters in a scrollable left sidebar, the plots filling the rest.

    Returns ``(sidebar, main)`` vertical layouts. The splitter is kept as
    ``page.splitter`` so its position can be saved with the window state.
    """

    outer = QtWidgets.QVBoxLayout(page)
    outer.setContentsMargins(0, 0, 0, 0)
    outer.setSpacing(0)
    # Page-wide controls above sidebar and plots (the shared data bar of G2
    # and XY), inside the page so the tab bar never moves between pages.
    page.header_slot = QtWidgets.QVBoxLayout()
    page.header_slot.setContentsMargins(10, 8, 10, 0)
    outer.addLayout(page.header_slot)
    page.splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal, page)
    page.splitter.setChildrenCollapsible(False)
    page.sidebar_scroll = QtWidgets.QScrollArea()
    page.sidebar_scroll.setWidgetResizable(True)
    page.sidebar_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
    page.sidebar_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    page.sidebar_scroll.setMinimumWidth(min_width)
    sidebar_content = QtWidgets.QWidget()
    sidebar = QtWidgets.QVBoxLayout(sidebar_content)
    sidebar.setContentsMargins(10, 8, 8, 10)
    sidebar.setSpacing(8)
    page.sidebar_scroll.setWidget(sidebar_content)
    main_widget = QtWidgets.QWidget()
    main = QtWidgets.QVBoxLayout(main_widget)
    main.setContentsMargins(6, 8, 10, 8)
    main.setSpacing(6)
    page.splitter.addWidget(page.sidebar_scroll)
    page.splitter.addWidget(main_widget)
    page.splitter.setStretchFactor(0, 0)
    page.splitter.setStretchFactor(1, 1)
    page.splitter.setSizes([default_width, 900])
    outer.addWidget(page.splitter, 1)
    return sidebar, main


def _button_grid(buttons, columns=2):
    """Equal-width action buttons, ``columns`` per row, for a sidebar."""

    widget = QtWidgets.QWidget()
    grid = QtWidgets.QGridLayout(widget)
    grid.setContentsMargins(0, 0, 0, 0)
    grid.setHorizontalSpacing(6)
    grid.setVerticalSpacing(6)
    for index, button in enumerate(buttons):
        grid.addWidget(button, index // columns, index % columns)
    return widget


def _section_label(text):
    label = QtWidgets.QLabel(text)
    label.setStyleSheet("font-weight: 600;")
    return label


def _shortcut_text(sequence):
    """A shortcut as this platform writes it: ⌘R on macOS, Ctrl+R elsewhere."""

    return QtGui.QKeySequence(sequence).toString(QtGui.QKeySequence.SequenceFormat.NativeText)


def _link_button(text, tooltip=""):
    """A borderless text link ("Copy", "Edit in XYProcessor") in the body font.

    A push button, not a tool button: macOS draws tool buttons in a smaller
    font, so the link looked like a footnote beside the text it belongs to.
    """

    button = QtWidgets.QPushButton(text)
    button.setFlat(True)
    button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
    button.setSizePolicy(QtWidgets.QSizePolicy.Policy.Fixed, QtWidgets.QSizePolicy.Policy.Fixed)
    button.setStyleSheet(
        "QPushButton { border: none; padding: 0 2px; color: palette(link); background: transparent; }"
        "QPushButton:hover { text-decoration: underline; }"
        "QPushButton:disabled { color: palette(mid); }"
    )
    if tooltip:
        button.setToolTip(tooltip)
    return button


def _section_box(title, *, header_widgets=()):
    """A bold section header (as on the analysis pages) above an untitled group box.

    Returns ``(container, box)``: add the container to the page and give the
    box its layout. ``header_widgets`` sit right-aligned on the header row.
    """

    container = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(3)
    header = QtWidgets.QHBoxLayout()
    header.setContentsMargins(2, 0, 0, 0)
    label = _section_label(title)
    label.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Fixed)
    header.addWidget(label)
    header.addStretch(1)
    for widget in header_widgets:
        header.addWidget(widget)
    layout.addLayout(header)
    box = QtWidgets.QGroupBox()
    box.setAccessibleName(title)
    # All spare height goes to the box: shared with the title row, a box
    # holding a word-wrapped label could end up below its own minimum.
    layout.addWidget(box, 1)
    return container, box


def _align_field_grids(*widgets):
    """Give stacked field grids common label columns, so fields line up down a sidebar."""

    grids = [widget.layout() for widget in widgets]
    for column in (0, 2):
        width = 0
        for grid in grids:
            for row in range(grid.rowCount()):
                item = grid.itemAtPosition(row, column)
                if item is not None and item.widget() is not None:
                    width = max(width, item.widget().sizeHint().width())
        for grid in grids:
            if column < grid.columnCount():
                grid.setColumnMinimumWidth(column, width)


def _style_sub_tabs(tabs):
    """Secondary tab bars (XY views) as a quiet underlined row.

    The document-mode bar drew a heavy grey strip with a barely lighter
    selected tab; here the selected view has primary text and an accent
    underline, the others secondary text. The weight stays the same so tabs
    do not shift when the selection changes.
    """

    bar = tabs.tabBar()
    bar.setDrawBase(False)
    bar.setExpanding(False)
    secondary = _secondary_text_color(bar.palette())
    accent = QtGui.QColor(PALETTE["blue_light"])
    bar.setStyleSheet(
        "QTabBar { background: transparent; }"
        "QTabBar::tab { background: transparent; border: none; "
        "border-bottom: 2px solid transparent; padding: 4px 12px 3px 12px; margin-right: 2px; "
        f"color: rgba({secondary.red()}, {secondary.green()}, {secondary.blue()}, {secondary.alpha()}); }}"
        "QTabBar::tab:hover:!selected { border-bottom: 2px solid rgba(0, 0, 0, 0.14); }"
        "QTabBar::tab:selected { color: palette(window-text); "
        f"border-bottom: 2px solid rgb({accent.red()}, {accent.green()}, {accent.blue()}); }}"
        "QTabBar::tab:disabled { color: rgba(0, 0, 0, 0.28); }"
    )
    return tabs


class ElidedPathEdit(QtWidgets.QLineEdit):
    """A path field that shows ``…/example/events`` while it is not being edited.

    A plain line edit scrolled to the end clipped the first visible glyph in
    half; here the middle of a long path is elided instead. ``text()`` and
    editing always use the full path, which is also the tooltip.
    """

    def __init__(self, *args):
        super().__init__(*args)
        self.textChanged.connect(self.setToolTip)
        self.setToolTip(super().text())

    def paintEvent(self, event):
        text = super().text()
        if self.hasFocus() or not text:
            super().paintEvent(event)
            return
        option = QtWidgets.QStyleOptionFrame()
        self.initStyleOption(option)
        painter = QtGui.QPainter(self)
        style = self.style()
        style.drawPrimitive(QtWidgets.QStyle.PrimitiveElement.PE_PanelLineEdit, option, painter, self)
        rect = style.subElementRect(QtWidgets.QStyle.SubElement.SE_LineEditContents, option, self)
        margins = self.textMargins()
        rect = rect.adjusted(margins.left() + 2, margins.top(), -margins.right() - 2, -margins.bottom())
        group = (QtGui.QPalette.ColorGroup.Active if self.isEnabled()
                 else QtGui.QPalette.ColorGroup.Disabled)
        painter.setPen(self.palette().color(group, QtGui.QPalette.ColorRole.Text))
        elided = self.fontMetrics().elidedText(text, QtCore.Qt.TextElideMode.ElideMiddle, rect.width())
        painter.drawText(rect, QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignLeft, elided)
        painter.end()


# Opacity of secondary text over the window colour: about 5.8:1 contrast on
# the light macOS window (#ececec), so captions stay readable from a distance
# yet clearly quieter than values.
SECONDARY_TEXT_ALPHA = 0.62


def _secondary_text_color(palette):
    """The window text colour at reduced opacity, for either colour scheme."""

    colour = QtGui.QColor(palette.color(QtGui.QPalette.ColorRole.WindowText))
    colour.setAlphaF(SECONDARY_TEXT_ALPHA)
    return colour


def _secondary(label):
    """Quieter text for captions, row names and hints that stays legible.

    The placeholder-text role used before 1.13 is drawn deliberately faint
    (about 1.8:1 on the macOS window) and made captions look disabled.
    Disabled labels keep the platform's disabled colour.
    """

    palette = label.palette()
    colour = _secondary_text_color(palette)
    for group in (QtGui.QPalette.ColorGroup.Active, QtGui.QPalette.ColorGroup.Inactive):
        palette.setColor(group, QtGui.QPalette.ColorRole.WindowText, colour)
    label.setPalette(palette)
    label.setForegroundRole(QtGui.QPalette.ColorRole.WindowText)
    return label


def _secondary_label(text):
    label = QtWidgets.QLabel(text)
    label.setWordWrap(True)
    return _secondary(label)


def _tabular_digits(font):
    """Equal-width digits, so numbers that update every shot do not jitter."""

    font.setFeature(QtGui.QFont.Tag("tnum"), 1)
    return font


class _WheelGuard(QtCore.QObject):
    """Ignore scroll-wheel input on a control that does not have focus."""

    def eventFilter(self, watched, event):
        if event.type() == QtCore.QEvent.Type.Wheel and not watched.hasFocus():
            event.ignore()
            return True
        return False


def _guard_wheel(widget):
    """Scrolling past a spin box or combo box must not silently change its value.

    The ignored wheel event still reaches the enclosing scroll area, so the
    sidebar scrolls instead. Click (or Tab into) the control to use the wheel.
    """

    if getattr(widget, "_wheel_guard", None) is not None:
        return widget
    if widget.focusPolicy() == QtCore.Qt.FocusPolicy.WheelFocus:
        # Otherwise the first wheel step would focus it and the next change it.
        widget.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
    guard = _WheelGuard(widget)
    widget.installEventFilter(guard)
    widget._wheel_guard = guard
    return widget


def _guard_wheel_controls(root):
    """Guard every spin box and combo box below ``root`` against stray scrolling."""

    for kind in (QtWidgets.QAbstractSpinBox, QtWidgets.QComboBox):
        for widget in root.findChildren(kind):
            _guard_wheel(widget)


def _set_stale_style(label, stale):
    """Mark a result label whose result predates the current inputs.

    A neutral grey tint with a left rule; amber stays reserved for "running".
    """

    label.setStyleSheet(
        "QLabel { background-color: rgba(118, 118, 118, 0.14); border-left: 3px solid #767676; "
        "border-radius: 3px; padding: 3px 6px; }"
        if stale else ""
    )


def _set_alert_style(label):
    """An inline warning that needs the operator's action (error red rule)."""

    red = QtGui.QColor(PALETTE["red"])
    label.setStyleSheet(
        "QLabel { background-color: rgba(%d, %d, %d, 0.10); border-left: 3px solid %s; "
        "border-radius: 3px; padding: 4px 6px; }" % (red.red(), red.green(), red.blue(), PALETTE["red"])
    )


def _clear_layout(layout):
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget()
        if widget is not None:
            widget.deleteLater()


def _show_error(parent, title, exc):
    QtWidgets.QMessageBox.critical(parent, title, str(exc))


# Lower-case "#rrggbb", the form QColor.name() reports.
MODULE_STATE_COLORS = {state: colour.lower() for state, colour in {
    "idle": PALETTE["idle"],
    "running": PALETTE["amber"],
    "complete": PALETTE["green"],
    "error": PALETTE["red"],
}.items()}


def _module_state_icon(state):
    """Status light: colour plus shape, sharp at every device-pixel ratio.

    A white halo keeps it visible on the blue selected tab, and an error is a
    rounded square rather than a dot, so it differs from "complete" without
    relying on red and green (which many colour-blind readers confuse).
    """

    icon = QtGui.QIcon()
    square = state == "error"
    for ratio in (1, 2, 3):
        pixmap = QtGui.QPixmap(14 * ratio, 14 * ratio)
        pixmap.setDevicePixelRatio(ratio)
        pixmap.fill(QtCore.Qt.GlobalColor.transparent)
        painter = QtGui.QPainter(pixmap)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(QtGui.QColor(255, 255, 255, 230))
        halo = QtCore.QRectF(0.8, 0.8, 12.4, 12.4)
        light = QtCore.QRectF(2, 2, 10, 10)
        if square:
            painter.drawRoundedRect(halo, 3.2, 3.2)
        else:
            painter.drawEllipse(halo)
        painter.setPen(QtGui.QPen(QtGui.QColor("#555555"), 0.7))
        painter.setBrush(QtGui.QColor(MODULE_STATE_COLORS[state]))
        if square:
            painter.drawRoundedRect(light, 2.2, 2.2)
        else:
            painter.drawEllipse(light)
        painter.end()
        icon.addPixmap(pixmap)
    return icon
