"""AGN high-order Balmer emission series (H-epsilon, n = 7, and up).

The broad-line region emits the Balmer lines from H-alpha up to the series
limit at 3647 Angstrom. The line tables stop at broad H-delta (n = 6). The
lines above it are too blended to fit one by one, but together they add a
pseudo-continuum between about 3650 and 4000 Angstrom that joins the Balmer
continuum at the edge (the "small blue bump"). This module renders those lines
(up to n = :data:`BALMER_SERIES_N_MAX`) as one component.

* Every line has the profile of the broad H-beta line: the same Gaussian
  components, widths and velocity offsets, shifted to the wavelength of each
  transition. Each Gaussian is defined in ln(wavelength).
* The line fluxes are case-B ratios to the broad H-beta flux
  (:data:`BALMER_SERIES_CASE_B_RATIO`) times one common scale factor.
* Only broad-line-region emission is modeled. The narrow high-order Balmer
  lines belong to the host nebular emission, so they are not added here.
* The series starts right after the last Balmer line of the line table it
  complements, so no transition is counted twice. The spectral line table ends
  with broad H-delta, so the spectral series starts at n = 7 (H-epsilon). The
  native (GRAHSP) photometric table ends with H-gamma and is kept identical to
  upstream GRAHSP, so the photometric series starts at n = 6 (H-delta).

The series is rendered on a fixed rest-frame ln(wavelength) grid. All lines
are placed exactly (as phase factors in Fourier space) and broadened with the
analytic Fourier transform of the H-beta profile, which costs one FFT instead
of one Gaussian per line and pixel. The result is resampled onto the requested
wavelengths by averaging over each pixel, so coarse SED grids keep the
integrated flux of the narrow, closely spaced lines.

This module is shared by the photometric model (:mod:`jaxsedfit.model`) and the
spectral components (:mod:`jaxsedfit.spectral_components`).
"""

from __future__ import annotations

import numpy as np
import jax.numpy as jnp

# Rydberg constant for hydrogen (reduced mass), in cm^-1.
RYDBERG_HYDROGEN_CM = 109677.58

# First upper level after each line table, and the last upper level of the
# series. n = 6 is H-delta and n = 7 is H-epsilon. At n = 50 the line sits
# 6 Angstrom (500 km/s) redward of the series limit, far below a broad-line
# width, so the blended high-n lines meet the Balmer continuum at the edge.
# The lines above n = 50 would add 1% of the H-beta flux (case-B ratios fall as
# n^-3) inside those last 6 Angstrom, where the broadened Balmer-continuum edge
# already describes the merged emission.
SPECTRAL_BALMER_SERIES_N_MIN = 7
NATIVE_BALMER_SERIES_N_MIN = 6
BALMER_SERIES_N_MAX = 50


def balmer_wavelength_vacuum(upper_level):
    """Return the vacuum wavelength (Angstrom) of the Balmer transition from ``upper_level`` to n = 2."""
    n = np.asarray(upper_level, dtype=float)
    return 1.0e8 / (RYDBERG_HYDROGEN_CM * (0.25 - 1.0 / n**2))


# Series limit (n -> infinity), 3647.05 Angstrom in vacuum.
BALMER_SERIES_LIMIT_A = 4.0e8 / RYDBERG_HYDROGEN_CM
HBETA_VACUUM_A = float(balmer_wavelength_vacuum(4))

BALMER_SERIES_UPPER_LEVELS = np.arange(NATIVE_BALMER_SERIES_N_MIN, BALMER_SERIES_N_MAX + 1)
BALMER_SERIES_WAVE_A = balmer_wavelength_vacuum(BALMER_SERIES_UPPER_LEVELS)

# Case-B flux ratios to H-beta at T = 1e4 K and low density (Storey & Hummer
# 1995; Osterbrock & Ferland 2006, Table 4.2) for H-delta to H10. Higher
# lines follow n^-3 from H10. The same scaling reproduces H8/H9 and H9/H10 of
# the table to 1%.
_TABULATED_CASE_B = {6: 0.259, 7: 0.159, 8: 0.105, 9: 0.0731, 10: 0.0530}
BALMER_SERIES_CASE_B_RATIO = np.asarray(
    [
        _TABULATED_CASE_B.get(int(n), _TABULATED_CASE_B[10] * (10.0 / float(n)) ** 3)
        for n in BALMER_SERIES_UPPER_LEVELS
    ],
    dtype=float,
)

# Case-B H-gamma/H-beta, used to continue the decrement of the native line table.
CASE_B_HGAMMA_TO_HBETA = 0.468

# Prior of the series scale factor in spectral fits: log-normal with median 1
# (case B) and a width of a factor of 3.
BALMER_SERIES_SCALE_PRIOR_SIGMA = float(np.log(3.0))

# Fixed rest-frame ln(wavelength) render grid: 2600-6000 Angstrom in 8192 steps
# of about 31 km/s. The lines lie between 3653 and 4103 Angstrom, so broad
# profiles up to about 20,000 km/s FWHM fit inside the grid without wrapping.
_GRID_LN_MIN = float(np.log(2600.0))
_GRID_LN_MAX = float(np.log(6000.0))
_GRID_SIZE = 8192
_GRID_STEP = (_GRID_LN_MAX - _GRID_LN_MIN) / _GRID_SIZE
_GRID_LN = _GRID_LN_MIN + _GRID_STEP * np.arange(_GRID_SIZE)
_GRID_FREQ = np.fft.rfftfreq(_GRID_SIZE, d=_GRID_STEP)
_LINE_OFFSET_LN = np.log(BALMER_SERIES_WAVE_A) - _GRID_LN_MIN


def balmer_series_line_weights(flux_density="fnu", n_min=SPECTRAL_BALMER_SERIES_N_MIN):
    """Return the peak-amplitude ratio of each series line to the H-beta anchor.

    The ratio of integrated fluxes is the case-B ratio. For Gaussians of equal
    width in ln(wavelength), the peak of an f_nu profile scales as
    ``flux * wavelength`` and the peak of an f_lambda profile as
    ``flux / wavelength``.

    Parameters
    ----------
    flux_density : {"fnu", "flambda"}
        Flux-density convention of the anchor amplitudes.
    n_min : int
        First upper level of the series; lines below it get zero weight.
    """
    included = BALMER_SERIES_UPPER_LEVELS >= int(n_min)
    if flux_density == "fnu":
        weights = BALMER_SERIES_CASE_B_RATIO * BALMER_SERIES_WAVE_A / HBETA_VACUUM_A
    elif flux_density == "flambda":
        weights = BALMER_SERIES_CASE_B_RATIO * HBETA_VACUUM_A / BALMER_SERIES_WAVE_A
    else:
        raise ValueError("flux_density must be 'fnu' or 'flambda'.")
    return np.where(included, weights, 0.0)


def _render_on_grid(anchor_amp, anchor_dmu, anchor_sig, scale, flux_density, extra_sigma_ln, n_min):
    """Render the series on the fixed ln(wavelength) grid."""
    freq = jnp.asarray(_GRID_FREQ)
    weights = jnp.asarray(scale, dtype=jnp.float64) * jnp.asarray(balmer_series_line_weights(flux_density, n_min))
    # Delta comb at the exact line positions, transformed analytically.
    comb = jnp.sum(
        weights[:, None] * jnp.exp(-2.0j * jnp.pi * freq[None, :] * jnp.asarray(_LINE_OFFSET_LN)[:, None]),
        axis=0,
    )
    amp = jnp.atleast_1d(jnp.asarray(anchor_amp, dtype=jnp.float64))
    dmu = jnp.atleast_1d(jnp.asarray(anchor_dmu, dtype=jnp.float64))
    sig = jnp.maximum(jnp.atleast_1d(jnp.asarray(anchor_sig, dtype=jnp.float64)), 1.0e-8)
    # Profiles narrower than the render step are widened to one step (flux kept),
    # which avoids ringing; broad-line widths are 30 or more steps.
    var = jnp.maximum(jnp.square(sig), _GRID_STEP**2) + jnp.square(jnp.asarray(extra_sigma_ln, dtype=jnp.float64))
    # Fourier transform of sum_j amp_j exp(-(x - dmu_j)^2 / (2 sig_j^2)), convolved
    # with a unit-area Gaussian of width extra_sigma_ln (flux is conserved).
    kernel = jnp.sum(
        (amp * sig * jnp.sqrt(2.0 * jnp.pi))[:, None]
        * jnp.exp(-2.0 * jnp.pi**2 * var[:, None] * jnp.square(freq)[None, :])
        * jnp.exp(-2.0j * jnp.pi * freq[None, :] * dmu[:, None]),
        axis=0,
    )
    return jnp.fft.irfft(comb * kernel, n=_GRID_SIZE) / _GRID_STEP


def _resample_pixel_average(wave, fine_wave, fine_values):
    """Average a finely sampled curve over the pixels of ``wave`` (1-D).

    Each pixel spans its smaller distance to a neighbor, centered on the pixel,
    so gaps, unsorted joins between spectra and padding never produce
    wide cells. Pixels finer than two render steps use linear interpolation.
    """
    wave = jnp.asarray(wave, dtype=jnp.float64)
    point = jnp.interp(wave, fine_wave, fine_values, left=0.0, right=0.0)
    if wave.shape[0] < 2:
        return point
    cumulative = jnp.concatenate(
        [
            jnp.zeros(1, dtype=jnp.float64),
            jnp.cumsum(0.5 * (fine_values[1:] + fine_values[:-1]) * jnp.diff(fine_wave)),
        ]
    )
    gaps = jnp.abs(jnp.diff(wave))
    left = jnp.concatenate([gaps[:1], gaps])
    right = jnp.concatenate([gaps, gaps[-1:]])
    width = jnp.minimum(left, right)
    lo = wave - 0.5 * width
    hi = wave + 0.5 * width
    averaged = (
        jnp.interp(hi, fine_wave, cumulative) - jnp.interp(lo, fine_wave, cumulative)
    ) / jnp.maximum(width, 1.0e-30)
    resolved = width > 2.0 * _GRID_STEP * jnp.abs(wave)
    return jnp.where(resolved, averaged, point)


def render_balmer_series(
    wave_rest,
    anchor_amp,
    anchor_dmu,
    anchor_sig,
    scale=1.0,
    *,
    flux_density="fnu",
    extra_sigma_ln=0.0,
    n_min=SPECTRAL_BALMER_SERIES_N_MIN,
):
    """Render the AGN high-order Balmer series (n_min to 50) tied to broad H-beta.

    Parameters
    ----------
    wave_rest : jax.Array
        Rest-frame wavelengths in Angstrom. A 1-D grid is averaged over its
        pixels (flux conserving); other shapes are point-sampled.
    anchor_amp, anchor_dmu, anchor_sig : jax.Array
        The Gaussian components of the broad H-beta profile in ln(wavelength):
        peak amplitudes (in the units of the output), center offsets from the
        H-beta rest wavelength and widths (sigma), each of shape (n_components,).
    scale : float or jax.Array
        Common factor on the case-B flux ratios (1 = case B).
    flux_density : {"fnu", "flambda"}
        Convention of ``anchor_amp`` and of the output.
    extra_sigma_ln : float or jax.Array
        Extra Gaussian broadening in ln(wavelength), such as the instrumental
        resolution, added in quadrature to every component.
    n_min : int
        First upper level: 7 (H-epsilon) for the spectral line table, 6
        (H-delta) for the native photometric table.

    Returns
    -------
    jax.Array
        The series on ``wave_rest``. It is zero outside 2600-6000 Angstrom,
        where the series has no flux.
    """
    wave_rest = jnp.asarray(wave_rest, dtype=jnp.float64)
    fine = _render_on_grid(anchor_amp, anchor_dmu, anchor_sig, scale, flux_density, extra_sigma_ln, n_min)
    fine_wave = jnp.exp(jnp.asarray(_GRID_LN))
    if wave_rest.ndim == 1:
        return _resample_pixel_average(wave_rest, fine_wave, fine)
    flat = jnp.interp(jnp.ravel(wave_rest), fine_wave, fine, left=0.0, right=0.0)
    return flat.reshape(wave_rest.shape)


def render_balmer_series_direct(
    wave_rest, anchor_amp, anchor_dmu, anchor_sig, scale=1.0, *, flux_density="fnu", n_min=SPECTRAL_BALMER_SERIES_N_MIN
):
    """Reference implementation that sums one Gaussian per line and component (for tests)."""
    lnwave = np.log(np.asarray(wave_rest, dtype=float))
    weights = float(scale) * balmer_series_line_weights(flux_density, n_min)
    total = np.zeros_like(lnwave)
    for weight, line_ln in zip(weights, np.log(BALMER_SERIES_WAVE_A)):
        for amp, dmu, sig in zip(np.atleast_1d(anchor_amp), np.atleast_1d(anchor_dmu), np.atleast_1d(anchor_sig)):
            total += weight * amp * np.exp(-0.5 * ((lnwave - line_ln - dmu) / sig) ** 2)
    return total


def hbeta_anchor_indices(component_names, broad_mask=None):
    """Return the indices of the broad H-beta Gaussian components (``Hb_br_*``)."""
    names = [str(name) for name in component_names]
    indices = [
        index
        for index, name in enumerate(names)
        if name == "Hb_br" or name.startswith("Hb_br_")
    ]
    if broad_mask is not None:
        mask = np.asarray(broad_mask)
        indices = [index for index in indices if bool(mask[index] > 0)]
    return np.asarray(indices, dtype=int)
