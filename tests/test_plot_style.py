import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, PowerNorm

from ultracold_analyst.plot_style import (
    NATURE_RCPARAMS,
    bin_centers,
    density_norm,
    format_value_uncertainty,
    nature_style_context,
    style_axes,
)


class PlotStyleTests(unittest.TestCase):
    def test_uncertainty_sets_the_displayed_decimal_place(self):
        self.assertEqual(format_value_uncertainty(1.01234, 0.00213, "µK"), "1.0123 ± 0.0021 µK")
        self.assertEqual(format_value_uncertainty(12.345, 1.6), "12.3 ± 1.6")
        self.assertEqual(format_value_uncertainty(1234.5, 56.0, "mm"), "1234 ± 56 mm")
        self.assertEqual(format_value_uncertainty(0.0271, 0.0), "0.0271")
        self.assertEqual(format_value_uncertainty(0.0271, float("nan"), "µK"), "0.0271 µK")
        self.assertEqual(format_value_uncertainty(float("nan"), 0.1), "—")
        self.assertEqual(format_value_uncertainty(None, 0.1), "—")

    def test_bin_centers_use_midpoints(self):
        self.assertTrue(
            np.allclose(bin_centers([0.0, 0.5, 1.5]), [0.25, 1.0])
        )

    def test_display_norm_does_not_transform_density_values(self):
        values = np.array([[0.0, 1.0], [4.0, 9.0]])
        original = values.copy()
        self.assertIsInstance(density_norm(values, 2), LogNorm)
        self.assertIsInstance(density_norm(values, 3), PowerNorm)
        self.assertTrue(np.array_equal(values, original))

    def test_nature_style_renders_vector_and_preview(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            with nature_style_context():
                fig, ax = plt.subplots(figsize=(3.5, 2.4))
                x = np.linspace(0.0, 1.0, 20)
                ax.plot(x, x**2, marker="o", label="signal")
                ax.set(xlabel="Time (s)", ylabel="Response (a.u.)")
                style_axes(ax)
                ax.legend()
                svg_path = Path(tmp_dir) / "style.svg"
                png_path = Path(tmp_dir) / "style.png"
                fig.savefig(svg_path)
                fig.savefig(png_path, dpi=150)
                plt.close(fig)
            self.assertGreater(svg_path.stat().st_size, 0)
            self.assertGreater(png_path.stat().st_size, 0)
        self.assertEqual(NATURE_RCPARAMS["svg.fonttype"], "none")
        self.assertEqual(NATURE_RCPARAMS["figure.dpi"], 120)
        self.assertEqual(NATURE_RCPARAMS["savefig.dpi"], 600)


if __name__ == "__main__":
    unittest.main()
