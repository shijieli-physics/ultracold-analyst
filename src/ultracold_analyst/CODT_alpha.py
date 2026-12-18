"""Crossed optical-dipole-trap model used by UltraCold Analyst.

Authors: Shijie Li, Yash Wath.

The optical potential retains the original two-level scalar approximation for
metastable helium.  Energies returned by :meth:`U` are joules; the public
``U_total`` and plotted arrays are the same potential divided by ``k_B`` and
therefore have units of kelvin (not a thermodynamic temperature).
"""

import numpy as np
from scipy.optimize import minimize

from .analysis_models import BOLTZMANN_J_PER_K, HELIUM4_MASS_KG


class CODT_simul:
    """Model two Gaussian beams crossing in the laboratory ``x-y`` plane.

    ``beam1`` propagates along ``+x``.  ``beam2`` propagates at
    ``cross_angle`` counter-clockwise from ``+x``.  Reported ``x``, ``y`` and
    ``z`` frequencies are local curvatures along the laboratory axes at the
    beam crossing; they are not the in-plane normal-mode eigenfrequencies.
    """

    def __init__(
        self,
        beam1_V,
        beam2_V,
        k1=1.0,
        k2=1.0,
        beam1_w0=60e-6,
        beam2_w0=50e-6,
        fit_trap_freq=1,
        cross_angle=90,
        fit_half_width_m=10e-6,
        beam2_center_offset_m=(0.0, 0.0, 0.0),
    ):
        beam2_center_offset_m = np.asarray(beam2_center_offset_m, dtype=float)
        finite_controls = np.asarray(
            [beam1_V, beam2_V, k1, k2, beam1_w0, beam2_w0,
             cross_angle, fit_half_width_m, *beam2_center_offset_m.ravel()],
            dtype=float,
        )
        if beam2_center_offset_m.shape != (3,):
            raise ValueError("beam2_center_offset_m must contain laboratory (x, y, z) offsets")
        if not np.isfinite(finite_controls).all():
            raise ValueError(
                "ODT voltages, calibration factors, waists, crossing angle, "
                "fit width, and beam-centre offsets must be finite"
            )
        if beam1_V < 0 or beam2_V < 0 or k1 < 0 or k2 < 0:
            raise ValueError("ODT voltages and power-to-voltage factors must be non-negative")
        if beam1_w0 <= 0 or beam2_w0 <= 0:
            raise ValueError("ODT beam waists must be positive")
        if fit_half_width_m <= 0:
            raise ValueError("ODT fit half-width must be positive")
        if fit_trap_freq not in (0, 1, False, True):
            raise ValueError("fit_trap_freq must be 0 or 1")

        self.beam1_V = float(beam1_V)
        self.beam2_V = float(beam2_V)
        self.beam1_P = float(beam1_V * k1)
        self.beam2_P = float(beam2_V * k2)
        self.beam1_w0 = float(beam1_w0)
        self.beam2_w0 = float(beam2_w0)
        self.fit_trap_freq = fit_trap_freq
        self.cross_angle = np.radians(float(cross_angle))
        self.fit_half_width_m = float(fit_half_width_m)
        self.beam2_center_offset_m = beam2_center_offset_m.copy()

        self.default_params()
        self.calculate_trap_characteristics()

    def default_params(self):
        """Populate the physical constants used by the potential."""
        c = 299792458.0
        lambda0_He = 1083.3e-9
        lambda_dip = 1550e-9
        self.params = {
            "c": c,
            "lambda_dip": lambda_dip,
            "kb": BOLTZMANN_J_PER_K,
            "m_He": HELIUM4_MASS_KG,
            "omega0_He": 2 * np.pi * c / lambda0_He,
            "Gamma_He": 2 * np.pi * 1.6e6,
            "omega_dip": 2 * np.pi * c / lambda_dip,
        }

    def joules_to_kelvin(self, energy_J):
        """Convert potential energy in joules to the equivalent ``U/k_B``."""
        return np.asarray(energy_J) / self.params["kb"]

    def kelvin_to_joules(self, potential_K):
        """Convert an equivalent potential in kelvin back to joules."""
        return np.asarray(potential_K) * self.params["kb"]

    def beam_basis(self, beam_axis):
        """Return orthonormal propagation and in-plane transverse unit vectors."""
        if beam_axis == "x":
            axis = np.array([1.0, 0.0, 0.0])
        elif beam_axis == "y":
            axis = np.array([0.0, 1.0, 0.0])
        elif beam_axis == "rotated":
            axis = np.array(
                [np.cos(self.cross_angle), np.sin(self.cross_angle), 0.0]
            )
        else:
            raise ValueError("beam_axis must be 'x', 'y', or 'rotated'")
        transverse = np.array([-axis[1], axis[0], 0.0])
        return axis, transverse

    def U(self, w0, r, ax, P):
        r"""Return one Gaussian-beam potential in joules.

        The propagated radius is
        ``w(s) = w0*sqrt(1 + (s/z_R)^2)``, with
        ``z_R = pi*w0^2/lambda``.  The intensity is
        ``2*P/(pi*w(s)^2) * exp(-2*r^2/w(s)^2)``.
        """
        z_R = np.pi * w0**2 / self.params["lambda_dip"]
        w_ax_sq = w0**2 * (1.0 + (np.asarray(ax) / z_R) ** 2)
        intensity = 2 * P / (np.pi * w_ax_sq) * np.exp(
            -2 * np.asarray(r) ** 2 / w_ax_sq
        )
        const_factor = -(
            3 * np.pi * self.params["c"] ** 2
            / (2 * self.params["omega0_He"] ** 3)
        ) * (
            self.params["Gamma_He"]
            / (self.params["omega0_He"] - self.params["omega_dip"])
            + self.params["Gamma_He"]
            / (self.params["omega0_He"] + self.params["omega_dip"])
        )
        return const_factor * intensity

    def U_beam(self, x, y, z, w0, P, beam_axis, center_m=(0.0, 0.0, 0.0)):
        """Return one beam's potential ``U/k_B`` relative to its waist centre."""
        center_m = np.asarray(center_m, dtype=float)
        if center_m.shape != (3,) or not np.isfinite(center_m).all():
            raise ValueError("beam centre must contain three finite laboratory coordinates")
        x = np.asarray(x) - center_m[0]
        y = np.asarray(y) - center_m[1]
        z = np.asarray(z) - center_m[2]
        axis, transverse = self.beam_basis(beam_axis)
        ax = axis[0] * x + axis[1] * y + axis[2] * z
        in_plane_transverse = (
            transverse[0] * x + transverse[1] * y + transverse[2] * z
        )
        r = np.sqrt(in_plane_transverse**2 + np.asarray(z) ** 2)
        return self.joules_to_kelvin(self.U(w0, r, ax, P))

    def U_total(self, x, y, z):
        """Return the total optical potential ``U/k_B`` in kelvin."""
        return self.U_beam(x, y, z, self.beam1_w0, self.beam1_P, "x") + self.U_beam(
            x, y, z, self.beam2_w0, self.beam2_P, "rotated",
            self.beam2_center_offset_m,
        )

    def U_total_Joules(self, x, y, z):
        """Return the same total optical potential in joules."""
        return self.kelvin_to_joules(self.U_total(x, y, z))

    def _beam_hessian_J_per_m2(self, w0, P, beam_axis):
        """Analytic Hessian of one beam at its waist centre."""
        axis, _ = self.beam_basis(beam_axis)
        axial_projector = np.outer(axis, axis)
        transverse_projector = np.eye(3) - axial_projector
        z_R = np.pi * w0**2 / self.params["lambda_dip"]
        U0_J = float(self.U(w0, 0.0, 0.0, P))
        return (
            (-2 * U0_J / z_R**2) * axial_projector
            + (-4 * U0_J / w0**2) * transverse_projector
        )

    def _find_trap_center_m(self):
        """Locate the combined optical-potential minimum in laboratory coordinates."""

        if not np.any(self.beam2_center_offset_m) or self.beam1_P + self.beam2_P == 0.0:
            return np.zeros(3, dtype=float)
        depth_1 = -float(self.U(self.beam1_w0, 0.0, 0.0, self.beam1_P))
        depth_2 = -float(self.U(self.beam2_w0, 0.0, 0.0, self.beam2_P))
        depth_sum = depth_1 + depth_2
        initial_m = (
            self.beam2_center_offset_m * depth_2 / depth_sum
            if depth_sum > 0.0 else np.zeros(3, dtype=float)
        )
        centres_um = np.vstack((np.zeros(3), self.beam2_center_offset_m)) * 1e6
        margin_um = 6.0 * max(self.beam1_w0, self.beam2_w0) * 1e6
        bounds = [
            (float(np.min(centres_um[:, index]) - margin_um),
             float(np.max(centres_um[:, index]) + margin_um))
            for index in range(3)
        ]
        result = minimize(
            lambda coordinate_um: float(self.U_total(*(coordinate_um * 1e-6)) * 1e6),
            initial_m * 1e6,
            method="L-BFGS-B",
            bounds=bounds,
            options={"ftol": 1e-14, "gtol": 1e-9, "maxiter": 500},
        )
        if not result.success or not np.isfinite(result.x).all():
            raise ValueError(f"ODT trap-centre search failed: {result.message}")
        return np.asarray(result.x, dtype=float) * 1e-6

    def optical_hessian_J_per_m2(self, position_m=None):
        """Return the local 3-D optical-potential Hessian.

        Coincident waists retain the exact analytic Hessian.  A displaced waist
        is evaluated at the combined trap minimum using centred finite
        differences of the same total-potential function used by the plots.
        """

        position_m = (
            np.zeros(3, dtype=float) if position_m is None
            else np.asarray(position_m, dtype=float)
        )
        if position_m.shape != (3,) or not np.isfinite(position_m).all():
            raise ValueError("Hessian position must contain three finite coordinates")
        if not np.any(self.beam2_center_offset_m) and not np.any(position_m):
            return self._beam_hessian_J_per_m2(
                self.beam1_w0, self.beam1_P, "x"
            ) + self._beam_hessian_J_per_m2(
                self.beam2_w0, self.beam2_P, "rotated"
            )

        step_m = max(min(self.beam1_w0, self.beam2_w0) / 1000.0, 20e-9)
        origin = float(self.U_total_Joules(*position_m))
        hessian = np.empty((3, 3), dtype=float)
        for i in range(3):
            step_i = np.zeros(3); step_i[i] = step_m
            hessian[i, i] = (
                float(self.U_total_Joules(*(position_m + step_i)))
                - 2.0 * origin
                + float(self.U_total_Joules(*(position_m - step_i)))
            ) / step_m**2
            for j in range(i):
                step_j = np.zeros(3); step_j[j] = step_m
                mixed = (
                    float(self.U_total_Joules(*(position_m + step_i + step_j)))
                    - float(self.U_total_Joules(*(position_m + step_i - step_j)))
                    - float(self.U_total_Joules(*(position_m - step_i + step_j)))
                    + float(self.U_total_Joules(*(position_m - step_i - step_j)))
                ) / (4.0 * step_m**2)
                hessian[i, j] = hessian[j, i] = mixed
        return hessian

    def calculate_trap_characteristics(self):
        self.trap_center_m = self._find_trap_center_m()
        self.trap_depth_K = -float(self.U_total(*self.trap_center_m))

        if self.fit_trap_freq == 1:
            hessian = self.optical_hessian_J_per_m2(self.trap_center_m)
            lab_curvatures = np.diag(hessian)
            curvature_scale = max(float(np.max(np.abs(hessian))), np.finfo(float).tiny)
            if np.any(lab_curvatures < -256.0 * np.finfo(float).eps * curvature_scale):
                raise ValueError("ODT potential is not locally confining along every laboratory axis")
            lab_frequencies = np.sqrt(
                np.clip(lab_curvatures, 0.0, None) / self.params["m_He"]
            ) / (
                2 * np.pi
            )
            self.trap_freq_x, self.trap_freq_y, self.trap_freq_z = lab_frequencies
        else:
            self.trap_freq_x = self.trap_freq_y = self.trap_freq_z = np.nan

        self._calculate_local_quadratic_fits()

    def _calculate_local_quadratic_fits(self, points=401):
        """Fit U = c0 + c1*q + c2*q^2 inside the declared local region.

        The normalized coordinate ``q=x/fit_half_width_m`` avoids ill-scaled
        polynomial coefficients.  Analytic Hessian frequencies remain the
        authoritative reported result; these fits are an explicit numerical
        validation and define the red plotted segments.
        """

        coordinate = np.linspace(-self.fit_half_width_m, self.fit_half_width_m, points)
        cx, cy, cz = self.trap_center_m
        profiles_J = (
            self.U_total_Joules(cx + coordinate, cy, cz),
            self.U_total_Joules(cx, cy + coordinate, cz),
            self.U_total_Joules(cx, cy, cz + coordinate),
        )
        q = coordinate / self.fit_half_width_m
        fitted_J = []
        frequencies = []
        relative_rms = []
        for values_J in profiles_J:
            coefficients = np.polynomial.polynomial.polyfit(q, values_J, 2)
            fit_J = np.polynomial.polynomial.polyval(q, coefficients)
            curvature = 2.0 * coefficients[2] / self.fit_half_width_m**2
            frequencies.append(
                np.sqrt(max(float(curvature), 0.0) / self.params["m_He"]) / (2.0 * np.pi)
            )
            scale = max(float(np.ptp(values_J)), np.finfo(float).tiny)
            relative_rms.append(float(np.sqrt(np.mean((values_J - fit_J) ** 2)) / scale))
            fitted_J.append(fit_J)
        self.fit_coordinate_m = coordinate
        self.quadratic_fit_profiles_K = tuple(self.joules_to_kelvin(v) for v in fitted_J)
        self.quadratic_fit_frequencies_Hz = np.asarray(frequencies)
        self.quadratic_fit_relative_rms = np.asarray(relative_rms)

    def _waist_coordinates(self, points, waist_multiples):
        """Resolve one or three waist-scaled laboratory-coordinate arrays."""
        if not isinstance(points, (int, np.integer)) or points < 3:
            raise ValueError("plot points must be an integer of at least three")
        multiples = np.asarray(waist_multiples, dtype=float)
        scalar_range = multiples.ndim == 0
        if scalar_range:
            multiples = np.repeat(multiples, 3)
        if multiples.shape != (3,) or not np.all(np.isfinite(multiples)) or np.any(multiples <= 0):
            raise ValueError("waist_multiples must be one or three finite positive values")
        max_waist_m = max(self.beam1_w0, self.beam2_w0)
        coordinates_m = tuple(
            np.linspace(-multiple * max_waist_m, multiple * max_waist_m, int(points))
            for multiple in multiples
        )
        if points % 2:
            # Keep the beam waist exactly on the middle sample despite roundoff.
            for axis in coordinates_m:
                axis[points // 2] = 0.0
        return coordinates_m, scalar_range

    def plot_profiles(self, points=1201, waist_multiples=4.0):
        """Return laboratory-axis profiles referenced to the beam-1 waist.

        The displayed coordinate origin is fixed at the beam-1 waist.  Each
        profile varies one laboratory coordinate while holding the other two
        at the fitted trap centre, so moving the beam-2 waist remains visible
        without changing the local harmonic fit convention.

        ``waist_multiples`` may be one positive scalar shared by x/y/z or three
        positive values for independent x/y/z half-ranges.  Each half-range is
        measured in units of the larger of the two beam waists.  A scalar
        returns one shared coordinate array; three values return three arrays.
        """

        coordinates_m, scalar_range = self._waist_coordinates(points, waist_multiples)
        cx, cy, cz = self.trap_center_m
        profiles = (
            self.U_total(coordinates_m[0], cy, cz),
            self.U_total(cx, coordinates_m[1], cz),
            self.U_total(cx, cy, coordinates_m[2]),
        )
        coordinates = coordinates_m[0] if scalar_range else coordinates_m
        return coordinates, profiles

    def potential_plane(self, plane="xy", points=151, waist_multiples=4.0):
        """Return a laboratory-coordinate potential plane with the third axis at zero.

        ``plane`` is ``"xy"``, ``"xz"`` or ``"yz"``.  The two returned
        coordinate arrays use their corresponding x/y/z waist-scaled ranges;
        the omitted laboratory coordinate is fixed exactly at zero.
        """

        plane = str(plane).lower()
        if plane not in {"xy", "xz", "yz"}:
            raise ValueError("potential plane must be 'xy', 'xz', or 'yz'")
        coordinates_m, _ = self._waist_coordinates(points, waist_multiples)
        axis_indices = {"x": 0, "y": 1, "z": 2}
        first_index, second_index = (axis_indices[name] for name in plane)
        first_m = coordinates_m[first_index]
        second_m = coordinates_m[second_index]
        first_grid_m, second_grid_m = np.meshgrid(first_m, second_m, indexing="xy")
        xyz = [0.0, 0.0, 0.0]
        xyz[first_index] = first_grid_m
        xyz[second_index] = second_grid_m
        potential_K = np.asarray(self.U_total(*xyz), dtype=float)
        return first_m, second_m, potential_K
