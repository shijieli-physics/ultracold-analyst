"""Numerical and import-safety tests for the crossed ODT model."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


from ultracold_analyst.CODT_alpha import CODT_simul
from ultracold_analyst.analysis_models import BOLTZMANN_J_PER_K, HELIUM4_MASS_KG


class OpticalDipoleTrapTests(unittest.TestCase):
    def test_shared_atomic_constants_are_authoritative(self):
        model = CODT_simul(0.0, 0.0)
        self.assertEqual(model.params["kb"], BOLTZMANN_J_PER_K)
        self.assertEqual(model.params["m_He"], HELIUM4_MASS_KG)

    def test_invalid_controls_fail_before_partial_nan_output(self):
        for arguments in (
            dict(beam1_V=-1.0, beam2_V=0.5),
            dict(beam1_V=1.0, beam2_V=0.5, beam1_w0=0.0),
            dict(beam1_V=1.0, beam2_V=0.5, beam2_w0=-1e-6),
            dict(beam1_V=1.0, beam2_V=0.5, cross_angle=np.nan),
            dict(beam1_V=1.0, beam2_V=0.5, beam2_center_offset_m=(0.0, 0.0)),
        ):
            with self.subTest(arguments=arguments):
                with self.assertRaises(ValueError):
                    CODT_simul(**arguments)

    def test_plot_profiles_resolve_the_waist_scale(self):
        model = CODT_simul(2.0, 0.6, beam1_w0=60e-6, beam2_w0=50e-6)
        coordinate_m, profiles = model.plot_profiles(points=1201)
        self.assertEqual(coordinate_m.shape, (1201,))
        self.assertEqual(len(profiles), 3)
        self.assertAlmostEqual(coordinate_m[0], -4.0 * 60e-6)
        self.assertAlmostEqual(coordinate_m[-1], 4.0 * 60e-6)
        for profile in profiles:
            self.assertEqual(profile.shape, coordinate_m.shape)
        midpoint = coordinate_m.size // 2
        self.assertAlmostEqual(profiles[0][midpoint], float(model.U_total(0.0, 0.0, 0.0)))

    def test_plot_profiles_accept_independent_axis_waist_ranges(self):
        model = CODT_simul(2.0, 0.6, beam1_w0=60e-6, beam2_w0=50e-6)
        coordinates_m, profiles = model.plot_profiles(
            points=301, waist_multiples=(2.0, 3.0, 5.0),
        )
        self.assertEqual(len(coordinates_m), 3)
        for coordinate_m, profile, multiple in zip(
            coordinates_m, profiles, (2.0, 3.0, 5.0),
        ):
            self.assertEqual(coordinate_m.shape, (301,))
            self.assertEqual(profile.shape, coordinate_m.shape)
            self.assertAlmostEqual(coordinate_m[0], -multiple * 60e-6)
            self.assertAlmostEqual(coordinate_m[-1], multiple * 60e-6)
        for invalid in ((1.0, 2.0), (1.0, 0.0, 2.0), (1.0, np.nan, 2.0)):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(
                ValueError, "one or three finite positive values",
            ):
                model.plot_profiles(waist_multiples=invalid)

    def test_potential_planes_fix_the_omitted_coordinate_at_zero(self):
        model = CODT_simul(
            2.0, 0.6, beam1_w0=60e-6, beam2_w0=50e-6,
            beam2_center_offset_m=(12e-6, -8e-6, 5e-6),
        )
        multiples = (2.0, 3.0, 5.0)
        axis_indices = {"x": 0, "y": 1, "z": 2}
        for plane in ("xy", "xz", "yz"):
            with self.subTest(plane=plane):
                first_m, second_m, potential_K = model.potential_plane(
                    plane, points=101, waist_multiples=multiples,
                )
                first_index, second_index = (axis_indices[name] for name in plane)
                self.assertAlmostEqual(first_m[-1], multiples[first_index] * 60e-6)
                self.assertAlmostEqual(second_m[-1], multiples[second_index] * 60e-6)
                first_grid_m, second_grid_m = np.meshgrid(first_m, second_m, indexing="xy")
                xyz = [0.0, 0.0, 0.0]
                xyz[first_index] = first_grid_m
                xyz[second_index] = second_grid_m
                np.testing.assert_array_equal(potential_K, model.U_total(*xyz))
        with self.assertRaisesRegex(ValueError, "'xy', 'xz', or 'yz'"):
            model.potential_plane("zz")

    def test_red_region_is_an_actual_local_quadratic_fit(self):
        model = CODT_simul(
            2.0, 0.6, k1=2.0, k2=1.5,
            beam1_w0=60e-6, beam2_w0=50e-6,
            cross_angle=100.0, fit_half_width_m=10e-6,
        )
        self.assertAlmostEqual(model.fit_coordinate_m[0], -10e-6)
        self.assertAlmostEqual(model.fit_coordinate_m[-1], 10e-6)
        np.testing.assert_allclose(
            model.quadratic_fit_frequencies_Hz,
            [model.trap_freq_x, model.trap_freq_y, model.trap_freq_z],
            rtol=0.02,
        )
        self.assertTrue(np.all(model.quadratic_fit_relative_rms < 0.003))
        with self.assertRaisesRegex(ValueError, "fit half-width"):
            CODT_simul(1.0, 1.0, fit_half_width_m=0.0)

    def test_fit_frequencies_update_with_fit_half_width(self):
        common = dict(
            beam1_V=2.0, beam2_V=0.6, k1=2.0, k2=1.5,
            beam1_w0=60e-6, beam2_w0=50e-6, cross_angle=100.0,
        )
        narrow = CODT_simul(**common, fit_half_width_m=5e-6)
        wide = CODT_simul(**common, fit_half_width_m=20e-6)
        self.assertFalse(
            np.allclose(
                narrow.quadratic_fit_frequencies_Hz,
                wide.quadratic_fit_frequencies_Hz,
                rtol=1e-3,
            )
        )
        # The exact Hessian reference is independent of the chosen fit window.
        np.testing.assert_array_equal(
            [narrow.trap_freq_x, narrow.trap_freq_y, narrow.trap_freq_z],
            [wide.trap_freq_x, wide.trap_freq_y, wide.trap_freq_z],
        )

    def test_rotated_beam_basis_is_orthonormal_for_arbitrary_angles(self):
        for angle_deg in (0.0, 17.0, 73.5, 100.0, 179.0):
            model = CODT_simul(0.0, 0.0, cross_angle=angle_deg)
            axis, transverse = model.beam_basis("rotated")
            self.assertAlmostEqual(float(np.dot(axis, transverse)), 0.0, places=14)
            self.assertAlmostEqual(float(np.linalg.norm(axis)), 1.0, places=14)
            self.assertAlmostEqual(float(np.linalg.norm(transverse)), 1.0, places=14)

    def test_equal_beams_at_ninety_degrees_have_xy_symmetry(self):
        model = CODT_simul(
            1.0,
            1.0,
            k1=2.0,
            k2=2.0,
            beam1_w0=60e-6,
            beam2_w0=60e-6,
            cross_angle=90.0,
        )
        _, (profile_x, profile_y, _) = model.plot_profiles()
        np.testing.assert_allclose(profile_x, profile_y, rtol=2e-14, atol=0.0)
        self.assertAlmostEqual(model.trap_freq_x, model.trap_freq_y, places=10)
        self.assertGreater(model.trap_freq_z, model.trap_freq_x)

    def test_beam2_lab_offset_moves_waist_and_combined_trap_center(self):
        offset_m = np.array([12e-6, -8e-6, 5e-6])
        beam2_only = CODT_simul(
            0.0, 1.0, k2=2.0, beam2_center_offset_m=offset_m,
        )
        np.testing.assert_allclose(
            beam2_only.trap_center_m, offset_m, rtol=0.0, atol=2e-12,
        )

        crossed = CODT_simul(
            2.0, 0.6, k1=2.0, k2=1.5,
            beam1_w0=60e-6, beam2_w0=50e-6,
            cross_angle=100.0, beam2_center_offset_m=offset_m,
        )
        np.testing.assert_array_equal(crossed.beam2_center_offset_m, offset_m)
        self.assertGreater(np.linalg.norm(crossed.trap_center_m), 1e-6)
        self.assertLessEqual(
            float(crossed.U_total(*crossed.trap_center_m)),
            float(crossed.U_total(0.0, 0.0, 0.0)),
        )
        coordinate_m, profiles = crossed.plot_profiles(points=1201)
        midpoint = coordinate_m.size // 2
        cx, cy, cz = crossed.trap_center_m
        beam1_waist_slices_K = (
            crossed.U_total(0.0, cy, cz),
            crossed.U_total(cx, 0.0, cz),
            crossed.U_total(cx, cy, 0.0),
        )
        for profile, expected_K in zip(profiles, beam1_waist_slices_K):
            self.assertAlmostEqual(float(profile[midpoint]), float(expected_K), places=15)
        self.assertEqual(float(coordinate_m[midpoint]), 0.0)
        self.assertAlmostEqual(coordinate_m[-1], 4.0 * crossed.beam1_w0)
        np.testing.assert_allclose(
            crossed.quadratic_fit_frequencies_Hz,
            [crossed.trap_freq_x, crossed.trap_freq_y, crossed.trap_freq_z],
            rtol=0.02,
        )

    def test_gaussian_on_axis_intensity_and_propagated_width(self):
        model = CODT_simul(0.0, 0.0)
        w0 = 55e-6
        power_W = 1.7
        z_R = np.pi * w0**2 / model.params["lambda_dip"]
        U_waist = model.U(w0, 0.0, 0.0, power_W)
        U_on_axis_at_z_R = model.U(w0, 0.0, z_R, power_W)
        self.assertAlmostEqual(float(U_on_axis_at_z_R / U_waist), 0.5, places=14)

        propagated_radius = w0 * np.sqrt(2.0)
        U_at_radius = model.U(w0, propagated_radius, z_R, power_W)
        self.assertAlmostEqual(
            float(U_at_radius / U_on_axis_at_z_R), np.exp(-2.0), places=14
        )

    def test_joule_kelvin_conversion_and_total_are_consistent(self):
        model = CODT_simul(1.2, 0.7, k1=2.3, k2=1.4)
        energies_J = np.array([-2.5e-28, 0.0, 7.0e-29])
        round_trip_J = model.kelvin_to_joules(model.joules_to_kelvin(energies_J))
        np.testing.assert_array_equal(round_trip_J, energies_J)

        points_m = np.array([-4e-6, 0.0, 7e-6])
        total_K = model.U_total(points_m, 2e-6, -1e-6)
        total_J = model.U_total_Joules(points_m, 2e-6, -1e-6)
        np.testing.assert_array_equal(total_J, model.kelvin_to_joules(total_K))

        direct_beam_sum_J = model.U(
            model.beam1_w0,
            np.sqrt((2e-6) ** 2 + (-1e-6) ** 2),
            points_m,
            model.beam1_P,
        )
        axis, transverse = model.beam_basis("rotated")
        axial = axis[0] * points_m + axis[1] * 2e-6
        radial = np.sqrt((transverse[0] * points_m + transverse[1] * 2e-6) ** 2 + (-1e-6) ** 2)
        direct_beam_sum_J += model.U(
            model.beam2_w0, radial, axial, model.beam2_P
        )
        np.testing.assert_allclose(total_J, direct_beam_sum_J, rtol=2e-15, atol=0.0)

    def test_reported_frequencies_match_independent_finite_differences(self):
        model = CODT_simul(
            2.0,
            0.6,
            k1=2.0,
            k2=1.5,
            beam1_w0=60e-6,
            beam2_w0=50e-6,
            cross_angle=100.0,
        )
        expected_Hz = np.array(
            [model.trap_freq_x, model.trap_freq_y, model.trap_freq_z]
        )
        origin_J = float(model.U_total_Joules(0.0, 0.0, 0.0))

        for step_m in (0.2e-6, 0.4e-6, 0.8e-6):
            finite_difference_Hz = []
            for axis_index in range(3):
                plus = [0.0, 0.0, 0.0]
                minus = [0.0, 0.0, 0.0]
                plus[axis_index] = step_m
                minus[axis_index] = -step_m
                curvature = (
                    float(model.U_total_Joules(*plus))
                    - 2 * origin_J
                    + float(model.U_total_Joules(*minus))
                ) / step_m**2
                finite_difference_Hz.append(
                    np.sqrt(curvature / model.params["m_He"]) / (2 * np.pi)
                )
            np.testing.assert_allclose(
                finite_difference_Hz, expected_Hz, rtol=5e-4, atol=0.0
            )

    def test_imports_have_no_output_figures_or_writes(self):
        script = """
import os
import sys
from pathlib import Path

before = set(Path.cwd().iterdir())
from ultracold_analyst import CODT_alpha
assert set(Path.cwd().iterdir()) == before
assert "matplotlib.pyplot" not in sys.modules
"""
        with tempfile.TemporaryDirectory() as temporary_directory:
            env = os.environ.copy()
            import ultracold_analyst
            env["PYTHONPATH"] = str(Path(ultracold_analyst.__file__).resolve().parents[1])
            env["MPLBACKEND"] = "Agg"
            env["MPLCONFIGDIR"] = temporary_directory
            completed = subprocess.run(
                [sys.executable, "-c", script],
                cwd=temporary_directory,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
        self.assertEqual(completed.returncode, 0, msg=completed.stderr)
        self.assertEqual(completed.stdout, "")
        self.assertEqual(completed.stderr, "")


if __name__ == "__main__":
    unittest.main()
