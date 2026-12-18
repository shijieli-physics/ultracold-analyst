"""Pure fitting and thermometry models used by the GUI and tests."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import erf
from typing import Callable, Sequence

import numpy as np
from scipy.optimize import curve_fit


BOLTZMANN_J_PER_K = 1.380649e-23
HELIUM4_MASS_KG = 6.646476989e-27
PLANCK_J_S = 6.62607015e-34
DEFAULT_GRAVITY_M_S2 = 9.80665
DEFAULT_DROP_DISTANCE_M = 0.45


@dataclass(frozen=True)
class FitResult:
    parameters: np.ndarray
    covariance: np.ndarray
    parameter_std: np.ndarray
    residuals: np.ndarray
    fit_mask: np.ndarray
    weighted: bool
    variance_explained: float
    # Fixed model constants the parameters refer to (for example the
    # arrival-time drop distance and gravity), so a curve can be redrawn.
    model_kwargs: dict = field(default_factory=dict)


@dataclass(frozen=True)
class FormFactorResult:
    predicted_g2_zero: float
    correlation_lengths_m: np.ndarray
    correlation_time_s: float
    thermal_cloud_sigma_m: float
    relative_snr: float
    inferred_atom_number: float
    thermal_rms_sizes_m: np.ndarray
    peak_spatial_density_m3: float
    thermal_de_broglie_wavelength_m: float
    phase_space_density: float


@dataclass(frozen=True)
class ThermalMCPExtrapolation:
    """Centered thermal-cloud extrapolation from a rectangular MCP window.

    Counts refer to the selected arrival-time window.  ``ideal_counts`` is a
    geometric model extrapolation to an unbounded transverse plane; it is not
    corrected for detector efficiency, dead time, or background.
    """

    measured_counts: float
    ideal_counts: float
    acceptance_fraction: float
    sigma_m: float
    peak_flux_density_kHz_mm2: float
    u_range_m: tuple[float, float]
    v_range_m: tuple[float, float]
    time_window_s: float


def calculate_form_factor(
    frequencies_Hz,
    temperature_K: float,
    detected_counts: float,
    tof_s: float,
    detector_resolution_m,
    quantum_efficiency: float = 1.0,
) -> FormFactorResult:
    """Calculate FF observables and thermal harmonic-trap densities for He-4.

    ``detected_counts`` controls the counting-statistics SNR.  Inferred atom
    number is corrected independently as ``detected_counts / quantum_efficiency``.
    Peak density and phase-space density assume a non-interacting thermal gas
    in a 3-D harmonic trap at the supplied frequencies and temperature.
    """

    frequencies = np.asarray(frequencies_Hz, dtype=float)
    resolution = np.asarray(detector_resolution_m, dtype=float)
    scalars = np.asarray(
        [temperature_K, detected_counts, tof_s, quantum_efficiency], dtype=float
    )
    if frequencies.shape != (3,) or resolution.shape != (2,):
        raise ValueError("three frequencies and two detector resolutions are required")
    if not np.isfinite(frequencies).all() or not np.isfinite(resolution).all() or not np.isfinite(scalars).all():
        raise ValueError("form-factor inputs must be finite")
    if np.any(frequencies <= 0.0) or np.any(resolution <= 0.0):
        raise ValueError("frequencies and detector resolutions must be positive")
    if temperature_K <= 0.0 or detected_counts <= 0.0 or tof_s <= 0.0:
        raise ValueError("temperature, detected counts, and TOF must be positive")
    if not 0.0 < quantum_efficiency <= 1.0:
        raise ValueError("quantum efficiency must lie in (0, 1]")

    thermal_speed = np.sqrt(BOLTZMANN_J_PER_K * temperature_K / HELIUM4_MASS_KG)
    correlation_lengths = PLANCK_J_S * tof_s * frequencies / (
        np.sqrt(HELIUM4_MASS_KG * BOLTZMANN_J_PER_K * temperature_K)
    )
    cloud_sigma = thermal_speed * tof_s
    dx, dy = resolution
    lx, ly, _ = correlation_lengths
    g2_zero = 1.0 + np.sqrt(
        (1.0 + dx**2 / cloud_sigma**2) / (1.0 + 4.0 * dx**2 / lx**2)
    ) * np.sqrt(
        (1.0 + dy**2 / cloud_sigma**2) / (1.0 + 4.0 * dy**2 / ly**2)
    )

    reference_frequencies = np.array([1204.0, 2450.0, 2728.0])
    reference_temperature = 20e-6
    reference_counts = 1800.0
    reference_speed = np.sqrt(BOLTZMANN_J_PER_K * reference_temperature / HELIUM4_MASS_KG)
    reference_lengths = PLANCK_J_S * tof_s * reference_frequencies / (
        np.sqrt(HELIUM4_MASS_KG * BOLTZMANN_J_PER_K * reference_temperature)
    )
    reference_sigma = reference_speed * tof_s
    reference_g2 = 1.0 + np.sqrt(
        (1.0 + dx**2 / reference_sigma**2) / (1.0 + 4.0 * dx**2 / reference_lengths[0]**2)
    ) * np.sqrt(
        (1.0 + dy**2 / reference_sigma**2) / (1.0 + 4.0 * dy**2 / reference_lengths[1]**2)
    )
    relative_snr = (g2_zero - 1.0) / (reference_g2 - 1.0) * np.sqrt(
        np.prod(correlation_lengths / reference_lengths)
        / (cloud_sigma / reference_sigma) ** 3
        * (detected_counts / reference_counts) ** 2
    )

    inferred_atoms = detected_counts / quantum_efficiency
    angular_frequencies = 2.0 * np.pi * frequencies
    trap_sizes = np.sqrt(
        BOLTZMANN_J_PER_K * temperature_K
        / (HELIUM4_MASS_KG * angular_frequencies**2)
    )
    peak_density = inferred_atoms / ((2.0 * np.pi) ** 1.5 * np.prod(trap_sizes))
    de_broglie = PLANCK_J_S / np.sqrt(
        2.0 * np.pi * HELIUM4_MASS_KG * BOLTZMANN_J_PER_K * temperature_K
    )
    phase_space_density = peak_density * de_broglie**3
    correlation_time = PLANCK_J_S * frequencies[2] / (
        np.sqrt(HELIUM4_MASS_KG * BOLTZMANN_J_PER_K * temperature_K)
        * DEFAULT_GRAVITY_M_S2
    )
    return FormFactorResult(
        predicted_g2_zero=float(g2_zero),
        correlation_lengths_m=correlation_lengths,
        correlation_time_s=float(correlation_time),
        thermal_cloud_sigma_m=float(cloud_sigma),
        relative_snr=float(relative_snr),
        inferred_atom_number=float(inferred_atoms),
        thermal_rms_sizes_m=trap_sizes,
        peak_spatial_density_m3=float(peak_density),
        thermal_de_broglie_wavelength_m=float(de_broglie),
        phase_space_density=float(phase_space_density),
    )


def gaussian_zero(x, amplitude, sigma, baseline):
    x_array = np.asarray(x, dtype=float)
    return baseline + amplitude * np.exp(-(x_array**2) / (2.0 * sigma**2))


def gaussian_full(x, amplitude, mean, sigma, baseline):
    x_array = np.asarray(x, dtype=float)
    return baseline + amplitude * np.exp(-((x_array - mean) ** 2) / (2.0 * sigma**2))


def arrival_time_density(
    time_s,
    velocity_width_m_s,
    amplitude,
    time_zero_s,
    baseline,
    *,
    drop_distance_m: float = DEFAULT_DROP_DISTANCE_M,
    gravity_m_s2: float = DEFAULT_GRAVITY_M_S2,
):
    """Arrival-time model retained from the legacy MB implementation.

    ``time_zero_s`` is the temporal origin.  The expansion TOF used for spatial
    thermometry is a separate experimental control and is intentionally not a
    parameter of this arrival-time distribution.
    """

    time_array = np.asarray(time_s, dtype=float)
    tau = time_array - time_zero_s
    safe_tau = np.where(np.abs(tau) > np.finfo(float).eps, tau, np.nan)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        prefactor = (
            velocity_width_m_s**2
            * (0.5 * gravity_m_s2 * safe_tau**2 + drop_distance_m)
            / safe_tau**2
        )
        exponent = -(
            (0.5 * gravity_m_s2 * safe_tau**2 - drop_distance_m) ** 2
            / (velocity_width_m_s**2 * safe_tau**2)
        )
        signal = amplitude * prefactor * np.exp(exponent)
    return np.where(np.isfinite(signal), baseline + signal, baseline)


def thermal_cloud_2d(x_m, y_m, temperature_K, amplitude, tof_s):
    if temperature_K <= 0 or tof_s <= 0:
        raise ValueError("temperature and TOF must be positive")
    exponent = -HELIUM4_MASS_KG * (
        np.asarray(x_m, dtype=float) ** 2 + np.asarray(y_m, dtype=float) ** 2
    ) / (2.0 * BOLTZMANN_J_PER_K * temperature_K * tof_s**2)
    return amplitude * np.exp(exponent)


def thermal_sigma_m(temperature_K: float, tof_s: float) -> float:
    if temperature_K <= 0 or tof_s <= 0:
        raise ValueError("temperature and TOF must be positive")
    return float(np.sqrt(BOLTZMANN_J_PER_K * temperature_K / HELIUM4_MASS_KG) * tof_s)


def thermal_mcp_extrapolation(
    measured_counts: float,
    temperature_K: float,
    tof_s: float,
    u_range_m,
    v_range_m,
    time_window_s: float,
) -> ThermalMCPExtrapolation:
    """Extrapolate measured MCP counts using a centered isotropic u-v Gaussian.

    The supplied u/v ranges are treated as the rectangular physical MCP edges.
    ``temperature_K`` is the shared transverse u-v temperature; it is independent
    of any temperature inferred from the arrival-time distribution.
    The returned acceptance is the analytic Gaussian probability within that
    rectangle.  Flux-density normalization uses the GUI convention of
    kHz/mm², so its integral over area in mm² and time in ms equals counts.
    """

    scalars = np.asarray(
        [measured_counts, temperature_K, tof_s, time_window_s], dtype=float
    )
    u_bounds = np.asarray(u_range_m, dtype=float)
    v_bounds = np.asarray(v_range_m, dtype=float)
    if u_bounds.shape != (2,) or v_bounds.shape != (2,):
        raise ValueError("u and v ranges must each contain two bounds")
    if not np.isfinite(scalars).all() or not np.isfinite(u_bounds).all() or not np.isfinite(v_bounds).all():
        raise ValueError("thermal MCP inputs must be finite")
    if measured_counts < 0.0:
        raise ValueError("measured counts must be non-negative")
    if temperature_K <= 0.0 or tof_s <= 0.0 or time_window_s <= 0.0:
        raise ValueError("temperature, TOF, and time window must be positive")
    if u_bounds[1] <= u_bounds[0] or v_bounds[1] <= v_bounds[0]:
        raise ValueError("u and v upper bounds must exceed their lower bounds")

    sigma_m = thermal_sigma_m(temperature_K, tof_s)
    root_two_sigma = np.sqrt(2.0) * sigma_m
    fraction_u = 0.5 * (
        erf(u_bounds[1] / root_two_sigma) - erf(u_bounds[0] / root_two_sigma)
    )
    fraction_v = 0.5 * (
        erf(v_bounds[1] / root_two_sigma) - erf(v_bounds[0] / root_two_sigma)
    )
    acceptance = float(fraction_u * fraction_v)
    if not 0.0 < acceptance <= 1.0:
        raise ValueError("thermal MCP acceptance is outside (0, 1]")

    ideal_counts = float(measured_counts / acceptance)
    sigma_mm = sigma_m * 1e3
    window_ms = time_window_s * 1e3
    peak_density = float(ideal_counts / (2.0 * np.pi * sigma_mm**2 * window_ms))
    return ThermalMCPExtrapolation(
        measured_counts=float(measured_counts),
        ideal_counts=ideal_counts,
        acceptance_fraction=acceptance,
        sigma_m=sigma_m,
        peak_flux_density_kHz_mm2=peak_density,
        u_range_m=(float(u_bounds[0]), float(u_bounds[1])),
        v_range_m=(float(v_bounds[0]), float(v_bounds[1])),
        time_window_s=float(time_window_s),
    )


def temperature_from_velocity_width_K(velocity_width_m_s: float) -> float:
    if velocity_width_m_s <= 0:
        raise ValueError("velocity width must be positive")
    return float(
        HELIUM4_MASS_KG * velocity_width_m_s**2 / (2.0 * BOLTZMANN_J_PER_K)
    )


def temperature_from_spatial_sigma_K(sigma_m: float, tof_s: float) -> float:
    if sigma_m <= 0 or tof_s <= 0:
        raise ValueError("sigma and TOF must be positive")
    return float(
        HELIUM4_MASS_KG * sigma_m**2 / (BOLTZMANN_J_PER_K * tof_s**2)
    )


def fit_curve(
    model: Callable,
    x,
    y,
    *,
    p0: Sequence[float],
    bounds=(-np.inf, np.inf),
    y_sigma=None,
    selection_mask=None,
    maxfev: int = 30_000,
    x_scale=None,
) -> FitResult:
    """Fit a model and retain the exact selection, covariance, and residuals."""

    x_array = np.asarray(x, dtype=float)
    y_array = np.asarray(y, dtype=float)
    if x_array.shape != y_array.shape or x_array.ndim != 1:
        raise ValueError("x and y must be one-dimensional arrays with equal shape")

    mask = np.isfinite(x_array) & np.isfinite(y_array)
    if selection_mask is not None:
        supplied_mask = np.asarray(selection_mask, dtype=bool)
        if supplied_mask.shape != mask.shape:
            raise ValueError("selection mask must match x and y")
        mask &= supplied_mask

    sigma_fit = None
    weighted = False
    if y_sigma is not None:
        sigma_array = np.asarray(y_sigma, dtype=float)
        if sigma_array.shape != mask.shape:
            raise ValueError("y_sigma must match x and y")
        valid_sigma = np.isfinite(sigma_array) & (sigma_array > 0)
        if np.count_nonzero(mask & valid_sigma) >= len(p0) + 1:
            mask &= valid_sigma
            sigma_fit = sigma_array[mask]
            weighted = True

    if np.count_nonzero(mask) < len(p0) + 1:
        raise ValueError("not enough selected finite points for the requested fit")

    optimizer_options = {} if x_scale is None else {"x_scale": x_scale}
    parameters, covariance = curve_fit(
        model,
        x_array[mask],
        y_array[mask],
        p0=np.asarray(p0, dtype=float),
        bounds=bounds,
        sigma=sigma_fit,
        absolute_sigma=weighted,
        maxfev=maxfev,
        **optimizer_options,
    )
    residuals = y_array - model(x_array, *parameters)
    selected_y = y_array[mask]
    selected_residuals = residuals[mask]
    total_sum_squares = float(np.sum((selected_y - np.mean(selected_y)) ** 2))
    residual_sum_squares = float(np.sum(selected_residuals**2))
    variance_explained = (
        1.0 - residual_sum_squares / total_sum_squares
        if total_sum_squares > 0.0
        else np.nan
    )
    with np.errstate(invalid="ignore"):
        parameter_std = np.sqrt(np.diag(covariance))
    return FitResult(
        parameters=np.asarray(parameters),
        covariance=np.asarray(covariance),
        parameter_std=np.asarray(parameter_std),
        residuals=np.asarray(residuals),
        fit_mask=mask,
        weighted=weighted,
        variance_explained=float(variance_explained),
    )


def _require_identifiable_width_fit(
    result: FitResult,
    y,
    *,
    amplitude_index: int,
    width_index: int,
    label: str,
    claim: str,
    minimum_variance_explained: float = 0.05,
) -> None:
    """Fail closed when a fitted profile cannot support a width-derived claim."""

    selected_y = np.asarray(y, dtype=float)[result.fit_mask]
    finite_y = selected_y[np.isfinite(selected_y)]
    if finite_y.size == 0:
        raise ValueError(f"{label} {claim} is not identifiable: no finite signal")

    scale = max(float(np.max(np.abs(finite_y))), np.finfo(float).tiny)
    signal_range = float(np.ptp(finite_y))
    numerical_floor = 256.0 * np.finfo(float).eps * scale
    if signal_range <= numerical_floor:
        raise ValueError(f"{label} {claim} is not identifiable: the data are flat")

    amplitude = float(result.parameters[amplitude_index])
    width = float(result.parameters[width_index])
    amplitude_std = float(result.parameter_std[amplitude_index])
    width_std = float(result.parameter_std[width_index])
    if not np.isfinite(amplitude) or amplitude <= max(numerical_floor, 0.05 * signal_range):
        raise ValueError(f"{label} {claim} is not identifiable: fitted signal amplitude is negligible")
    if not np.isfinite(width) or width <= 0.0:
        raise ValueError(f"{label} {claim} is not identifiable: fitted width is invalid")
    if not np.isfinite(amplitude_std) or not np.isfinite(width_std):
        raise ValueError(f"{label} {claim} is not identifiable: fit covariance is singular")
    if amplitude_std > 0.0 and amplitude / amplitude_std < 1.0:
        raise ValueError(f"{label} {claim} is not identifiable: signal amplitude is below 1-sigma")
    if width_std > 0.0 and width_std / width >= 1.0:
        raise ValueError(f"{label} {claim} is not identifiable: width uncertainty is at least 100%")
    if (
        not np.isfinite(result.variance_explained)
        or result.variance_explained < minimum_variance_explained
    ):
        raise ValueError(
            f"{label} {claim} is not identifiable: the model explains less than "
            f"{minimum_variance_explained:.0%} of the selected variance"
        )


def fit_g2_gaussian(x, g2, error, p0) -> FitResult:
    tiny = np.finfo(float).eps
    result = fit_curve(
        gaussian_zero,
        x,
        g2,
        p0=p0,
        bounds=([0.0, tiny, -np.inf], [np.inf, np.inf, np.inf]),
        y_sigma=error,
    )
    _require_identifiable_width_fit(
        result,
        g2,
        amplitude_index=0,
        width_index=1,
        label="G2-fit",
        claim="correlation width",
    )
    return result


def estimate_g2_gaussian_p0(x, g2):
    """Data-derived (A, sigma, offset) seed for ``gaussian_zero`` fits of g².

    The offset is the median of the outer half of the separations (the
    uncorrelated level), A is the innermost finite bin above that offset, and
    sigma is the smallest separation at which the excess has fallen below
    A·exp(-1/2), bounded below by half a bin and above by the span. Only the
    starting point of the optimizer is affected, never the fitted model.
    """

    x_array = np.abs(np.asarray(x, dtype=float))
    y_array = np.asarray(g2, dtype=float)
    finite = np.isfinite(x_array) & np.isfinite(y_array)
    if np.count_nonzero(finite) < 3:
        raise ValueError("G2-fit initial values need at least three finite g² bins")
    order = np.argsort(x_array[finite], kind="stable")
    separation = x_array[finite][order]
    values = y_array[finite][order]
    outer = values[len(values) // 2:]
    offset = float(np.median(outer))
    steps = np.diff(np.unique(separation))
    bin_width = float(np.min(steps[steps > 0])) if np.any(steps > 0) else float(separation[-1]) or 1.0
    span = max(float(separation[-1]), bin_width)
    amplitude = float(values[0] - offset)
    if not amplitude > 0.0:
        # The bounds require A >= 0; start just above zero rather than failing.
        amplitude = max(1e-3 * abs(offset), 1e-6)
    below = np.nonzero(values - offset < amplitude * np.exp(-0.5))[0]
    sigma = float(separation[below[0]]) if below.size else span / 2.0
    sigma = float(np.clip(sigma, 0.5 * bin_width, span))
    return amplitude, sigma, offset


def estimate_gaussian_p0(x, y, selection=None):
    """Data-derived (amplitude, mean, sigma, baseline) seed for ``gaussian_full``.

    Uses the selected finite points: the minimum as baseline, the peak height
    above it as amplitude, and the first two moments of the baseline-subtracted
    profile as centre and width (bounded by the bin width and the span).
    """

    x_array = np.asarray(x, dtype=float)
    y_array = np.asarray(y, dtype=float)
    mask = np.isfinite(x_array) & np.isfinite(y_array)
    if selection is not None:
        mask &= np.asarray(selection, dtype=bool)
    if np.count_nonzero(mask) < 3:
        raise ValueError("not enough selected finite points to estimate initial values")
    xs, ys = x_array[mask], y_array[mask]
    baseline = float(np.min(ys))
    weights = np.clip(ys - baseline, 0.0, None)
    total = float(weights.sum())
    if total <= 0.0:
        raise ValueError("spatial-fit temperature is not identifiable: the data are flat")
    mean = float(np.sum(weights * xs) / total)
    sigma = float(np.sqrt(np.sum(weights * (xs - mean) ** 2) / total))
    span = float(np.ptp(xs))
    step = float(np.min(np.diff(np.unique(xs)))) if np.unique(xs).size > 1 else span
    sigma = min(max(sigma, step), span)
    return [float(np.max(ys) - baseline), mean, sigma, baseline]


def fit_spatial_gaussian(x_m, density, p0=None, excluded_interval=None) -> FitResult:
    """Gaussian fit of a marginal; ``p0=None`` estimates the seed from the data."""

    x_array = np.asarray(x_m, dtype=float)
    selection = np.ones(x_array.shape, dtype=bool)
    if excluded_interval is not None:
        lower, upper = map(float, excluded_interval)
        if lower < upper:
            selection = (x_array <= lower) | (x_array >= upper)
    if p0 is None:
        p0 = estimate_gaussian_p0(x_array, density, selection)
    tiny = np.finfo(float).eps
    result = fit_curve(
        gaussian_full,
        x_array,
        density,
        p0=p0,
        bounds=(
            [0.0, float(np.min(x_array)), tiny, -np.inf],
            [np.inf, float(np.max(x_array)), np.inf, np.inf],
        ),
        selection_mask=selection,
    )
    _require_identifiable_width_fit(
        result,
        density,
        amplitude_index=0,
        width_index=2,
        label="spatial-fit",
        claim="temperature",
    )
    observed_span = float(np.ptp(x_array[result.fit_mask]))
    if result.parameters[2] > observed_span:
        raise ValueError(
            "spatial-fit temperature is not identifiable: fitted sigma exceeds the observed coordinate span"
        )
    return result


def fit_arrival_time(
    time_s, flux, p0=None, *, temperature_guess_K=None,
    drop_distance_m: float = DEFAULT_DROP_DISTANCE_M,
    gravity_m_s2: float = DEFAULT_GRAVITY_M_S2,
) -> FitResult:
    """Fit the arrival-time distribution with data-scaled multi-start seeds.

    The user-facing temperature guess sets only the velocity-width scale. The
    temporal origin, baseline, and dimensionful model amplitude are initialized
    from the observed profile and remain fitted parameters. ``p0`` is retained
    as an optional programmatic seed and participates as one additional start.
    ``drop_distance_m`` and ``gravity_m_s2`` are fixed experiment constants;
    they are returned in ``FitResult.model_kwargs``.
    """

    drop_distance_m = float(drop_distance_m)
    gravity_m_s2 = float(gravity_m_s2)
    if not (np.isfinite(drop_distance_m) and drop_distance_m > 0.0
            and np.isfinite(gravity_m_s2) and gravity_m_s2 > 0.0):
        raise ValueError("drop distance and gravity must be positive and finite")
    model_kwargs = {"drop_distance_m": drop_distance_m, "gravity_m_s2": gravity_m_s2}

    time_array = np.asarray(time_s, dtype=float)
    flux_array = np.asarray(flux, dtype=float)
    if time_array.shape != flux_array.shape or time_array.ndim != 1:
        raise ValueError("time_s and flux must be one-dimensional arrays with equal shape")
    finite = np.isfinite(time_array) & np.isfinite(flux_array)
    if np.count_nonzero(finite) < 5:
        raise ValueError("not enough finite arrival-time points for the requested fit")
    finite_flux = flux_array[finite]
    flux_scale = max(float(np.max(np.abs(finite_flux))), np.finfo(float).tiny)
    if float(np.ptp(finite_flux)) <= 256.0 * np.finfo(float).eps * flux_scale:
        raise ValueError("arrival-time-fit temperature is not identifiable: the data are flat")

    epsilon_s = max(np.ptp(time_array), 1.0) * np.finfo(float).eps
    upper_time_zero = float(np.min(time_array) - epsilon_s)
    tiny_velocity = np.sqrt(np.finfo(float).eps)

    if temperature_guess_K is not None:
        temperature_guess_K = float(temperature_guess_K)
        if not np.isfinite(temperature_guess_K) or temperature_guess_K <= 0.0:
            raise ValueError("arrival-time temperature guess must be positive and finite")
        velocity_guess = np.sqrt(
            2.0 * BOLTZMANN_J_PER_K * temperature_guess_K / HELIUM4_MASS_KG
        )
    elif p0 is not None:
        supplied = np.asarray(p0, dtype=float)
        if supplied.shape != (4,):
            raise ValueError("arrival-time p0 must contain velocity, amplitude, time zero, and baseline")
        velocity_guess = float(supplied[0])
    else:
        raise ValueError("an arrival-time temperature guess or p0 is required")
    if not np.isfinite(velocity_guess) or velocity_guess <= 0.0:
        raise ValueError("arrival-time velocity-width guess must be positive and finite")

    model = lambda t, v0, amplitude, time_zero, baseline: arrival_time_density(
        t, v0, amplitude, time_zero, baseline, **model_kwargs
    )
    finite_indices = np.flatnonzero(finite)
    peak_index = int(finite_indices[np.argmax(finite_flux)])
    ballistic_time_s = np.sqrt(2.0 * drop_distance_m / gravity_m_s2)
    estimated_time_zero_s = float(time_array[peak_index] - ballistic_time_s)
    baseline_guess = float(np.percentile(finite_flux, 10.0))
    signal_height = max(float(np.max(finite_flux) - baseline_guess), np.finfo(float).tiny)
    time_zero_step_s = max(
        5.0 * float(np.median(np.diff(np.sort(time_array[finite])))),
        0.01,
    )

    candidates = []
    for velocity_factor in (0.5, 1.0, 2.0):
        candidate_velocity = max(tiny_velocity, velocity_guess * velocity_factor)
        for time_shift in (-time_zero_step_s, 0.0, time_zero_step_s):
            candidate_time_zero = min(
                estimated_time_zero_s + time_shift,
                upper_time_zero - epsilon_s,
            )
            unit_signal = model(
                time_array, candidate_velocity, 1.0, candidate_time_zero, 0.0
            )
            unit_peak = float(np.nanmax(unit_signal[finite]))
            if np.isfinite(unit_peak) and unit_peak > np.finfo(float).tiny:
                candidates.append(np.array([
                    candidate_velocity,
                    signal_height / unit_peak,
                    candidate_time_zero,
                    baseline_guess,
                ]))
    if p0 is not None:
        supplied = np.asarray(p0, dtype=float).copy()
        supplied[0] = max(supplied[0], tiny_velocity)
        supplied[1] = max(supplied[1], 0.0)
        supplied[2] = min(supplied[2], upper_time_zero - epsilon_s)
        if np.isfinite(supplied).all():
            candidates.append(supplied)
    if not candidates:
        raise ValueError("arrival-time-fit could not construct a finite initial model")

    valid_results = []
    rejected_results = []
    for initial in candidates:
        try:
            result = fit_curve(
                model,
                time_array,
                flux_array,
                p0=initial,
                bounds=(
                    [tiny_velocity, 0.0, -np.inf, -np.inf],
                    [np.inf, np.inf, upper_time_zero, np.inf],
                ),
                x_scale="jac",
            )
            _require_identifiable_width_fit(
                result,
                flux_array,
                amplitude_index=1,
                width_index=0,
                label="arrival-time-fit",
                claim="temperature",
            )
            if upper_time_zero - result.parameters[2] <= 10.0 * epsilon_s:
                raise ValueError(
                    "arrival-time-fit temperature is not identifiable: temporal origin is pinned to its bound"
                )
            valid_results.append(result)
        except (RuntimeError, ValueError) as exc:
            rejected_results.append(exc)

    if not valid_results:
        if rejected_results:
            raise ValueError(str(rejected_results[-1])) from rejected_results[-1]
        raise ValueError("arrival-time-fit temperature is not identifiable")
    best = max(valid_results, key=lambda result: result.variance_explained)
    return replace(best, model_kwargs=model_kwargs)


_AXIS = {"x": "u", "y": "v"}


def summarize_fit(kind, result, tof_s=None):
    """Return the physical quantities the XY tab reports for one fit result."""

    popt, perr = result.parameters, result.parameter_std
    if kind == "tof":
        temperature = temperature_from_velocity_width_K(popt[0])
        return {
            "tof_T_uK": temperature * 1e6,
            "tof_T_err_uK": 2 * temperature * perr[0] / popt[0] * 1e6,
        }
    axis = _AXIS[kind]
    sigma = float(popt[2])
    temperature = temperature_from_spatial_sigma_K(sigma, tof_s)
    return {
        f"{axis}_center_mm": float(popt[1]) * 1e3,
        f"{axis}_sigma_mm": sigma * 1e3,
        f"{axis}_sigma_err_mm": float(perr[2]) * 1e3,
        f"{axis}_T_uK": temperature * 1e6,
        f"{axis}_T_err_uK": 2 * temperature * perr[2] / sigma * 1e6,
        "tof_s": tof_s,
    }
