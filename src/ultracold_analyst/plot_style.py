"""Shared Nature-inspired Matplotlib styling for UltraCold Analyst.

The module is intentionally side-effect free.  The GUI entry point calls
``apply_nature_style`` once; tests and scripts may instead use
``nature_style_context``.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LogNorm, Normalize, PowerNorm


PALETTE = {
    "blue": "#0F4D92",
    "blue_light": "#3775BA",
    "orange": "#D97904",
    "teal": "#2A9D8F",
    "red": "#B64342",
    "violet": "#7C6CCF",
    "grey": "#767676",
    "dark": "#272727",
    "light": "#D9D9D9",
    # Status colours shared by the module lights and plots.
    "amber": "#F2B705",
    "green": "#2E9D55",
    "idle": "#9E9E9E",
}

# Density maps: magma, with empty bins and bins below the colour range drawn
# in its darkest colour. A logarithmic scale masks empty bins; without this
# they showed the white axes face, which reads like the densest bins.
DENSITY_CMAP = mpl.colormaps["magma"].with_extremes(
    bad=mpl.colormaps["magma"](0.0), under=mpl.colormaps["magma"](0.0),
)

# Publication export widths (Nature: single column 89 mm, double 183 mm).
SINGLE_COLUMN_IN = 89 / 25.4
DOUBLE_COLUMN_IN = 183 / 25.4

SERIES_COLORS = (
    PALETTE["blue"],
    PALETTE["orange"],
    PALETTE["teal"],
    PALETTE["red"],
    PALETTE["violet"],
)

NATURE_RCPARAMS = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "normal",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.prop_cycle": mpl.cycler(color=SERIES_COLORS),
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "legend.fontsize": 8,
    # Fit parameters are the legend title; no larger than the entries.
    "legend.title_fontsize": 8,
    "legend.frameon": False,
    "lines.linewidth": 1.4,
    "lines.markersize": 4.5,
    "errorbar.capsize": 2.5,
    # Math text in the same face as the labels: the default DejaVu Sans
    # differs visibly on screen and is referenced by name in editable SVGs.
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.sf": "Arial",
    "mathtext.fallback": "stixsans",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    # Exports are always on white paper, whatever the on-screen background.
    "savefig.facecolor": "white",
    # Qt supplies the physical device-pixel ratio on Retina displays, so the
    # logical figure DPI can stay stable without enlarging labels or layouts.
    "figure.dpi": 120,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def apply_nature_style(screen_background: str | None = None) -> None:
    """Apply the application's publication-style plotting defaults.

    ``screen_background`` sets the on-screen figure colour (normally the
    window colour) so plots sit in the interface instead of on a white sheet;
    saved figures keep ``savefig.facecolor`` (white).
    """

    mpl.rcParams.update(NATURE_RCPARAMS)
    if screen_background:
        mpl.rcParams["figure.facecolor"] = screen_background


@contextmanager
def nature_style_context() -> Iterator[None]:
    """Temporarily apply the shared style without changing caller defaults."""

    with mpl.rc_context(NATURE_RCPARAMS):
        yield


def style_axes(ax, *, subtle_grid: bool = False):
    """Apply consistent axis treatment and return *ax* for composition."""

    ax.tick_params(which="both", width=0.8, color=PALETTE["dark"])
    if subtle_grid:
        ax.grid(axis="y", color=PALETTE["light"], linewidth=0.5, alpha=0.55)
        ax.set_axisbelow(True)
    else:
        ax.grid(False)
    return ax


def add_note(ax, text: str = "", *, loc: str = "left"):
    """Small grey annotation just above the axes, in place of a sentence title.

    Returns the text artist so that live updates can call ``set_text``.
    """

    x, ha = (0.0, "left") if loc == "left" else (1.0, "right")
    return ax.text(
        x, 1.015, text, transform=ax.transAxes, ha=ha, va="bottom",
        fontsize=8, color=PALETTE["grey"],
    )


def add_panel_label(ax, label: str, *, x: float = -0.12, y: float = 1.03):
    """Add a compact bold panel label in axes coordinates and return it."""

    return ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10,
        fontweight="bold",
        color=PALETTE["dark"],
    )


def bin_centers(edges) -> np.ndarray:
    """Return centers for a validated one-dimensional bin-edge array."""

    edge_array = np.asarray(edges, dtype=float)
    if edge_array.ndim != 1 or edge_array.size < 2:
        raise ValueError("bin edges must be a one-dimensional array of length >= 2")
    if not np.all(np.diff(edge_array) > 0):
        raise ValueError("bin edges must be strictly increasing")
    return 0.5 * (edge_array[:-1] + edge_array[1:])


def density_norm(values, mode: int):
    """Return a value-preserving display normalization for a density map.

    ``mode=1`` is linear, ``mode=2`` is logarithmic, and ``mode=3`` is a
    square-root power normalization.  The underlying density is never altered.
    """

    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        raise ValueError("density map contains no finite values")

    vmax = float(np.max(finite))
    if mode == 1:
        vmin = float(np.min(finite))
        if vmax <= vmin:
            vmax = vmin + max(abs(vmin), 1.0) * np.finfo(float).eps
        return Normalize(vmin=vmin, vmax=vmax)

    positive = finite[finite > 0]
    if positive.size == 0:
        raise ValueError("logarithmic and square-root displays require positive values")
    vmin = float(np.min(positive))
    if vmax <= vmin:
        vmax = np.nextafter(vmin, np.inf)
    if mode == 2:
        return LogNorm(vmin=vmin, vmax=vmax)
    if mode == 3:
        return PowerNorm(gamma=0.5, vmin=0.0, vmax=vmax)
    raise ValueError(f"unknown density display mode: {mode}")


def format_value_uncertainty(value, uncertainty, unit=""):
    """``value ± uncertainty unit`` rounded to two significant uncertainty digits.

    Display only. A fixed number of decimals printed ``1.01 ± 0.00 µK`` for a
    small uncertainty, which reads as exact; here the uncertainty sets the
    decimal place (``1.0123 ± 0.0021 µK``). Without a usable uncertainty the
    value keeps three significant digits.
    """

    suffix = f" {unit}" if unit else ""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(value):
        return "—"
    try:
        uncertainty = abs(float(uncertainty))
    except (TypeError, ValueError):
        uncertainty = float("nan")
    if not np.isfinite(uncertainty) or uncertainty == 0.0:
        return f"{value:.3g}{suffix}"
    decimals = min(max(0, 1 - int(np.floor(np.log10(uncertainty)))), 9)
    return f"{value:.{decimals}f} ± {uncertainty:.{decimals}f}{suffix}"
