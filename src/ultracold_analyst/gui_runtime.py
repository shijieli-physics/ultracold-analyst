"""Initialize one Qt binding, Matplotlib backend and shared OpenGL contexts."""

import os
# This application is implemented with PySide6.  Matplotlib otherwise chooses
# whichever Qt binding it discovers first; an environment containing both
# PyQt6 and PySide6 can then load two incompatible QtCore libraries on macOS.
os.environ["QT_API"] = "pyside6"

from PySide6 import QtCore, QtGui, QtWidgets

# pyqtgraph 0.14 caches some OpenGL shader programs at class level.  Every
# QOpenGLWidget must therefore belong to the same Qt share group; otherwise a
# shader compiled by the first 3-D window is an invalid program ID in the next
# window.  Qt requires this application attribute before QApplication exists.
QtCore.QCoreApplication.setAttribute(
    QtCore.Qt.ApplicationAttribute.AA_ShareOpenGLContexts,
)

import numpy as np
import matplotlib
matplotlib.use("qtagg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import math_to_image
from matplotlib.ticker import MaxNLocator

try:
    import pyqtgraph as pg
    import pyqtgraph.opengl as gl
except ImportError:  # Reported through Show 3D instead of preventing app startup.
    pg = gl = None

# This module is the single place that initializes Qt, Matplotlib and
# pyqtgraph; the GUI modules import these names from here.
__all__ = [
    "FigureCanvasQTAgg", "FontProperties", "MaxNLocator", "NavigationToolbar2QT",
    "QtCore", "QtGui", "QtWidgets", "gl", "math_to_image", "matplotlib", "np", "pg", "plt",
]
