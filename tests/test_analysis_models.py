import unittest
from math import erf

import numpy as np

from ultracold_analyst.analysis_models import (
    estimate_g2_gaussian_p0,
    estimate_gaussian_p0,
    BOLTZMANN_J_PER_K,
    HELIUM4_MASS_KG,
    arrival_time_density,
    fit_arrival_time,
    fit_g2_gaussian,
    fit_spatial_gaussian,
    gaussian_full,
    gaussian_zero,
    temperature_from_spatial_sigma_K,
    thermal_cloud_2d,
    thermal_mcp_extrapolation,
    thermal_sigma_m,
    calculate_form_factor,
    PLANCK_J_S,
)


class AnalysisModelTests(unittest.TestCase):
    def test_form_factor_quantum_efficiency_and_phase_space_density(self):
        frequencies = np.array([1200.0, 900.0, 1500.0])
        temperature = 4e-6
        unity = calculate_form_factor(
            frequencies, temperature, 1000.0, 0.300, [100e-6, 100e-6], 1.0
        )
        half = calculate_form_factor(
            frequencies, temperature, 1000.0, 0.300, [100e-6, 100e-6], 0.5
        )
        self.assertAlmostEqual(half.inferred_atom_number, 2.0 * unity.inferred_atom_number)
        self.assertAlmostEqual(half.peak_spatial_density_m3, 2.0 * unity.peak_spatial_density_m3)
        self.assertAlmostEqual(half.phase_space_density, 2.0 * unity.phase_space_density)
        expected_psd = (
            unity.inferred_atom_number
            * PLANCK_J_S**3
            * np.prod(frequencies)
            / (BOLTZMANN_J_PER_K * temperature) ** 3
        )
        self.assertTrue(np.isclose(unity.phase_space_density, expected_psd, rtol=2e-15))
        self.assertEqual(unity.relative_snr, half.relative_snr)

    def test_form_factor_rejects_invalid_quantum_efficiency(self):
        for efficiency in (0.0, -0.1, 1.01):
            with self.subTest(efficiency=efficiency):
                with self.assertRaisesRegex(ValueError, "quantum efficiency"):
                    calculate_form_factor(
                        [1, 2, 3], 1e-6, 10, 0.3, [1e-4, 1e-4], efficiency
                    )

    def test_thermal_sigma_and_temperature_are_inverse(self):
        temperature_K = 3.2e-6
        tof_s = 0.307
        sigma_m = thermal_sigma_m(temperature_K, tof_s)
        recovered_K = temperature_from_spatial_sigma_K(sigma_m, tof_s)
        self.assertTrue(np.isclose(recovered_K, temperature_K, rtol=1e-12))

    def test_thermal_cloud_uses_supplied_tof(self):
        x = np.array([[0.0, 0.01]])
        y = np.zeros_like(x)
        short = thermal_cloud_2d(x, y, 2e-6, 1.0, 0.2)
        long = thermal_cloud_2d(x, y, 2e-6, 1.0, 0.4)
        self.assertGreater(long[0, 1], short[0, 1])

    def test_rectangular_mcp_extrapolation_has_analytic_acceptance(self):
        temperature_K = 1.38e-6
        tof_s = 0.430
        measured_counts = 4237.5
        result = thermal_mcp_extrapolation(
            measured_counts,
            temperature_K,
            tof_s,
            (-0.040, 0.040),
            (-0.040, 0.040),
            0.030,
        )
        expected_axis_fraction = erf(0.040 / (np.sqrt(2.0) * result.sigma_m))
        self.assertTrue(
            np.isclose(result.acceptance_fraction, expected_axis_fraction**2, rtol=1e-14)
        )
        self.assertTrue(np.isclose(result.sigma_m * 1e3, 23.0226, rtol=2e-4))
        self.assertTrue(np.isclose(result.acceptance_fraction, 0.84216, rtol=2e-4))
        self.assertTrue(np.isclose(result.ideal_counts, 5031.7, rtol=2e-4))
        self.assertAlmostEqual(
            result.ideal_counts * result.acceptance_fraction,
            measured_counts,
            places=10,
        )
        self.assertGreater(result.ideal_counts, measured_counts)

    def test_thermal_model_density_integrates_to_measured_mcp_counts(self):
        result = thermal_mcp_extrapolation(
            2500.0, 2.1e-6, 0.390, (-0.035, 0.045), (-0.030, 0.040), 0.025
        )
        u_edges = np.linspace(*result.u_range_m, 801)
        v_edges = np.linspace(*result.v_range_m, 701)
        u = 0.5 * (u_edges[:-1] + u_edges[1:])
        v = 0.5 * (v_edges[:-1] + v_edges[1:])
        uu, vv = np.meshgrid(u, v)
        density = thermal_cloud_2d(
            uu,
            vv,
            2.1e-6,
            result.peak_flux_density_kHz_mm2,
            0.390,
        )
        integrated_counts = (
            np.sum(density)
            * np.diff(u_edges)[0]
            * 1e3
            * np.diff(v_edges)[0]
            * 1e3
            * result.time_window_s
            * 1e3
        )
        self.assertTrue(np.isclose(integrated_counts, result.measured_counts, rtol=2e-6))

    def test_wide_mcp_limit_recovers_measured_count(self):
        result = thermal_mcp_extrapolation(
            900.0, 3e-6, 0.3, (-1.0, 1.0), (-1.0, 1.0), 0.02
        )
        self.assertAlmostEqual(result.acceptance_fraction, 1.0, places=14)
        self.assertAlmostEqual(result.ideal_counts, 900.0, places=10)

    def test_thermal_mcp_extrapolation_rejects_invalid_ranges(self):
        for u_range, v_range in (
            ((0.04, -0.04), (-0.04, 0.04)),
            ((-0.04, 0.04), (0.01, 0.01)),
            ((-0.04, np.nan), (-0.04, 0.04)),
        ):
            with self.subTest(u_range=u_range, v_range=v_range):
                with self.assertRaises(ValueError):
                    thermal_mcp_extrapolation(
                        100.0, 1e-6, 0.4, u_range, v_range, 0.03
                    )

    def test_spatial_fit_recovers_synthetic_gaussian(self):
        x = np.linspace(-0.03, 0.03, 301)
        expected = np.array([5.0, 0.002, 0.007, 0.3])
        density = gaussian_full(x, *expected)
        result = fit_spatial_gaussian(x, density, [4.5, 0.0, 0.006, 0.2])
        self.assertTrue(
            np.allclose(result.parameters, expected, rtol=1e-5, atol=1e-9)
        )
        self.assertLess(np.max(np.abs(result.residuals)), 1e-8)
        self.assertGreater(result.variance_explained, 0.999999)

    def test_thermometry_rejects_flat_non_identifiable_data(self):
        x = np.linspace(-0.03, 0.03, 101)
        with self.assertRaisesRegex(ValueError, "not identifiable.*flat"):
            fit_spatial_gaussian(x, np.ones_like(x), [1.0, 0.0, 0.006, 1.0])

        time_s = np.linspace(0.24, 0.39, 101)
        with self.assertRaisesRegex(ValueError, "not identifiable.*flat"):
            fit_arrival_time(time_s, np.ones_like(time_s), [0.18, 1.0, 0.0, 1.0])

    def test_arrival_fit_recovers_identifiable_synthetic_signal(self):
        time_s = np.linspace(0.24, 0.39, 180)
        expected = np.array([0.18, 7.5, 0.0, 0.04])
        flux = arrival_time_density(time_s, *expected)
        result = fit_arrival_time(time_s, flux, [0.16, 6.5, -0.002, 0.03])
        self.assertTrue(np.allclose(result.parameters, expected, rtol=2e-4, atol=2e-7))
        self.assertGreater(result.variance_explained, 0.999999)

    def test_arrival_fit_auto_initialization_needs_only_temperature_scale(self):
        time_s = np.linspace(0.41015, 0.43985, 100)
        expected_temperature_K = 1.38e-6
        expected_velocity = np.sqrt(
            2.0 * BOLTZMANN_J_PER_K * expected_temperature_K / HELIUM4_MASS_KG
        )
        expected = np.array([expected_velocity, 5289.0, 0.12764, 7.62])
        flux = arrival_time_density(time_s, *expected)

        result = fit_arrival_time(
            time_s, flux, temperature_guess_K=1.0e-6,
        )

        self.assertTrue(np.allclose(result.parameters, expected, rtol=2e-4, atol=2e-7))
        self.assertGreater(result.variance_explained, 0.999999)

    def test_arrival_fit_uses_supplied_drop_distance_and_gravity(self):
        time_s = np.linspace(0.30, 0.36, 120)
        constants = {"drop_distance_m": 0.50, "gravity_m_s2": 9.80}
        velocity = np.sqrt(2.0 * BOLTZMANN_J_PER_K * 2e-6 / HELIUM4_MASS_KG)
        expected = np.array([velocity, 900.0, 0.0, 3.0])
        flux = arrival_time_density(time_s, *expected, **constants)

        result = fit_arrival_time(time_s, flux, temperature_guess_K=1e-6, **constants)

        self.assertTrue(np.allclose(result.parameters, expected, rtol=2e-4, atol=2e-7))
        self.assertEqual(result.model_kwargs, constants)
        with self.assertRaisesRegex(ValueError, "drop distance and gravity"):
            fit_arrival_time(time_s, flux, temperature_guess_K=1e-6, gravity_m_s2=0.0)

    def test_spatial_fit_estimates_its_own_initial_values(self):
        x = np.linspace(-0.04, 0.04, 101)
        expected = np.array([2.5, 0.004, 0.009, 0.3])
        density = gaussian_full(x, *expected)
        seed = estimate_gaussian_p0(x, density)
        self.assertAlmostEqual(seed[3], density.min())
        self.assertLess(abs(seed[1] - expected[1]), 1e-3)
        result = fit_spatial_gaussian(x, density)  # no user guesses
        np.testing.assert_allclose(result.parameters, expected, rtol=1e-6, atol=1e-9)
        excluded = fit_spatial_gaussian(x, density, excluded_interval=(-0.005, 0.01))
        self.assertFalse(excluded.fit_mask[(x > -0.005) & (x < 0.01)].any())
        with self.assertRaisesRegex(ValueError, "flat"):
            estimate_gaussian_p0(x, np.ones_like(x))

    def test_g2_fit_uses_valid_supplied_uncertainties(self):
        x = np.linspace(0.0, 8e-4, 80)
        expected = np.array([0.35, 1.4e-4, 1.0])
        g2 = gaussian_zero(x, *expected)
        error = np.full_like(x, 0.01)
        result = fit_g2_gaussian(x, g2, error, [0.3, 1e-4, 1.0])
        self.assertTrue(result.weighted)
        self.assertTrue(
            np.allclose(result.parameters, expected, rtol=1e-5, atol=1e-10)
        )

    def test_g2_seed_estimate_starts_the_fit_near_the_peak(self):
        x = np.linspace(0.0, 8e-4, 40)
        expected = np.array([0.35, 1.4e-4, 1.0])
        rng = np.random.default_rng(5)
        g2 = gaussian_zero(x, *expected) + rng.normal(0.0, 0.01, x.size)
        g2[7] = np.nan  # undefined mixed-shot bins are skipped
        amplitude, sigma, offset = estimate_g2_gaussian_p0(x, g2)
        self.assertAlmostEqual(offset, 1.0, delta=0.02)
        self.assertAlmostEqual(amplitude, 0.35, delta=0.05)
        self.assertGreater(sigma, 0.5 * expected[1])
        self.assertLess(sigma, 2.0 * expected[1])
        finite = np.isfinite(g2)
        result = fit_g2_gaussian(x[finite], g2[finite], np.full(finite.sum(), 0.01), [amplitude, sigma, offset])
        np.testing.assert_allclose(result.parameters, expected, rtol=0.1)
        # Negative separations and a dip still give a valid, bounded start.
        seeds = estimate_g2_gaussian_p0(np.linspace(-4e-4, 4e-4, 9), np.r_[1.0] * np.ones(9) - 0.1 * (np.arange(9) == 4))
        self.assertGreater(seeds[0], 0.0)
        with self.assertRaisesRegex(ValueError, "three finite"):
            estimate_g2_gaussian_p0([0.0, 1.0], [1.0, 1.0])

    def test_g2_fit_rejects_flat_non_identifiable_peak(self):
        x = np.linspace(0.0, 8e-4, 80)
        with self.assertRaisesRegex(ValueError, "correlation width.*not identifiable.*flat"):
            fit_g2_gaussian(
                x, np.ones_like(x), np.full_like(x, 0.01), [0.2, 1e-4, 1.0]
            )

    def test_declared_constants_give_expected_k_over_m_scale(self):
        self.assertTrue(
            np.isclose(
                BOLTZMANN_J_PER_K / HELIUM4_MASS_KG, 2077.3, rtol=5e-4
            )
        )


if __name__ == "__main__":
    unittest.main()
