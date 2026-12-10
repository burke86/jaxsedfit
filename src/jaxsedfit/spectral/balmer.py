"""AGN Balmer continuum and high-order Balmer series: one model for every fit.

The broad-line region emits a Balmer continuum blueward of the Balmer limit
(3647.05 Angstrom in vacuum) and the Balmer lines up to that limit. The lines
above the last tabulated broad Balmer line are too blended to fit one by one,
but together they fill about 3650-4000 Angstrom and join the continuum at the
edge (the "small blue bump"). This module renders both pieces. The photometric
model (:mod:`jaxsedfit.model`), the joint spectral components
(:mod:`jaxsedfit.spectral_components`) and the standalone spectral model behind
jaxqsofit (:mod:`jaxsedfit.spectral_model`) all use it.

Balmer continuum (:func:`balmer_continuum`)
    The GRAHSP form: a blackbody at ``te`` (15,000 K) times
    ``1 - exp(-tau (lambda / lambda_edge)^3)``, zero redward of the edge before
    broadening, and normalized so that ``norm`` is the flux density at the edge
    before broadening. The edge is convolved exactly with a Gaussian of
    velocity sigma ``vel`` (not a FWHM), plus an optional instrumental sigma.

High-order Balmer series (:func:`render_balmer_series`)
    * Every line has the profile of the broad H-beta line: the same Gaussian
      components, widths and velocity offsets in ln(wavelength), shifted to the
      vacuum wavelength of the transition.
    * The line fluxes are case-B ratios to the broad H-beta flux
      (:data:`BALMER_SERIES_CASE_B_RATIO`) times one common scale factor.
    * Only broad-line-region emission is modeled. The narrow high-order Balmer
      lines belong to the host nebular emission, so they are not added here.
    * The series starts right after the last broad Balmer line of the line
      table it complements (:func:`balmer_series_first_level`), so no
      transition is counted twice. The default spectral table ends with broad
      H-delta, so its series starts at H-epsilon (n = 7). The native (GRAHSP)
      photometric table ends with H-gamma and is kept identical to upstream
      GRAHSP, so its series starts at H-delta (n = 6).

Both pieces are rendered on one fixed rest-frame ln(wavelength) grid and
broadened by FFT. The series lines enter as exact phase factors in Fourier
space and are broadened with the analytic transform of the H-beta profile, so
the cost is one FFT instead of one Gaussian per line and pixel. The results
are averaged over the pixels of the requested grid, so coarse SED grids keep
the integrated flux of the narrow, closely spaced lines.
"""

from __future__ import annotations

import functools

import numpy as np
import jax
import jax.numpy as jnp

C_KMS = 299792.458
# Rydberg constant for hydrogen (reduced mass), in cm^-1.
RYDBERG_HYDROGEN_CM = 109677.58
BALMER_CONTINUUM_TE_K = 15000.0

# Last upper level of the series. At n = 50 the line sits 6 Angstrom (500 km/s)
# redward of the series limit, far below a broad-line width, so the blended
# high-n lines meet the Balmer continuum at the edge. The lines above n = 50
# would add 1% of the H-beta flux (case-B ratios fall as n^-3) inside those
# last 6 Angstrom, where the broadened continuum edge already describes the
# merged emission.
BALMER_SERIES_N_MAX = 50
# Lowest tabulated series level (H-gamma), and the lowest first level used by
# any path (H-delta): the native GRAHSP table ends with H-gamma.
_SERIES_N_LOWEST = 5
NATIVE_SERIES_N_MIN = 6


def balmer_wavelength_vacuum(upper_level):
    """Return the vacuum wavelength (Angstrom) of the Balmer transition from ``upper_level`` to n = 2."""
    n = np.asarray(upper_level, dtype=float)
    return 1.0e8 / (RYDBERG_HYDROGEN_CM * (0.25 - 1.0 / n**2))


# Series limit (n -> infinity), 3647.05 Angstrom in vacuum. The continuum edge
# sits at the same wavelength, so the continuum and the lines meet there.
BALMER_SERIES_LIMIT_A = 4.0e8 / RYDBERG_HYDROGEN_CM
BALMER_EDGE_A = BALMER_SERIES_LIMIT_A
HBETA_VACUUM_A = float(balmer_wavelength_vacuum(4))

BALMER_SERIES_UPPER_LEVELS = np.arange(_SERIES_N_LOWEST, BALMER_SERIES_N_MAX + 1)
BALMER_SERIES_WAVE_A = balmer_wavelength_vacuum(BALMER_SERIES_UPPER_LEVELS)

# Case-B flux ratios to H-beta at T = 1e4 K and low density (Storey & Hummer
# 1995; Osterbrock & Ferland 2006, Table 4.2) for H-gamma to H10. Higher lines
# follow n^-3 from H10, which reproduces H8/H9 and H9/H10 of the table to 1%.
_TABULATED_CASE_B = {5: 0.468, 6: 0.259, 7: 0.159, 8: 0.105, 9: 0.0731, 10: 0.0530}
BALMER_SERIES_CASE_B_RATIO = np.asarray(
    [
        _TABULATED_CASE_B.get(int(n), _TABULATED_CASE_B[10] * (10.0 / float(n)) ** 3)
        for n in BALMER_SERIES_UPPER_LEVELS
    ],
    dtype=float,
)
CASE_B_HGAMMA_TO_HBETA = _TABULATED_CASE_B[5]
# Flux density per Angstrom of the blended case-B series just redward of the
# limit, per unit H-beta flux. With r_n = r_10 (10/n)^3 and line spacing
# |d lambda / dn| = 3.2e9 / (R_H n^3) Angstrom at large n, the ratio is
# r_10 * 1000 * R_H / 3.2e9 = 1.82e-3 per Angstrom, independent of n.
BALMER_SERIES_EDGE_DENSITY_PER_HBETA = _TABULATED_CASE_B[10] * 1.0e3 * RYDBERG_HYDROGEN_CM / 3.2e9

# Prior of the series scale factor in spectral fits: log-normal with median 1
# (case B) and a width of a factor of 3.
BALMER_SERIES_SCALE_PRIOR_SIGMA = float(np.log(3.0))

# Shared rest-frame ln(wavelength) render grid: 300-6000 Angstrom in 32768
# steps of about 27 km/s. The continuum falls to 4e-8 of its edge value at
# 300 Angstrom and is zero at 6000 Angstrom, so the periodic FFT sees no jump
# or kink at the ends. Below 300 Angstrom the continuum is evaluated
# unbroadened; above 6000 Angstrom both pieces are zero.
_GRID_LN_MIN = float(np.log(300.0))
_GRID_LN_MAX = float(np.log(6000.0))
_GRID_SIZE = 32768
_GRID_STEP = (_GRID_LN_MAX - _GRID_LN_MIN) / _GRID_SIZE
_GRID_LN = _GRID_LN_MIN + _GRID_STEP * np.arange(_GRID_SIZE)
_GRID_WAVE = np.exp(_GRID_LN)
_GRID_FREQ = np.fft.rfftfreq(_GRID_SIZE, d=_GRID_STEP)
_LINE_OFFSET_LN = np.log(BALMER_SERIES_WAVE_A) - _GRID_LN_MIN


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _gaussian_transfer(sigma_ln):
    """Fourier transfer function of a unit-area Gaussian of width ``sigma_ln``."""
    freq = jnp.asarray(_GRID_FREQ)
    return jnp.exp(-2.0 * jnp.pi**2 * jnp.square(sigma_ln) * jnp.square(freq))


def _resample_pixel_average(wave, fine_wave, fine_values):
    """Average a finely sampled curve over the pixels of ``wave`` (1-D).

    Each pixel spans its smaller distance to a neighbor, centered on the pixel,
    so gaps, unsorted joins between spectra and padding never produce wide
    cells. Pixels finer than two render steps use linear interpolation.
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


def _to_output_grid(wave, fine):
    """Map a curve on the render grid onto ``wave`` (pixel averages for 1-D grids)."""
    wave = jnp.asarray(wave, dtype=jnp.float64)
    fine_wave = jnp.asarray(_GRID_WAVE)
    if wave.ndim == 1:
        return _resample_pixel_average(wave, fine_wave, fine)
    flat = jnp.interp(jnp.ravel(wave), fine_wave, fine, left=0.0, right=0.0)
    return flat.reshape(wave.shape)


# ---------------------------------------------------------------------------
# Balmer continuum
# ---------------------------------------------------------------------------


def balmer_continuum_unbroadened(wave, norm, tau, te=BALMER_CONTINUUM_TE_K):
    """Return the GRAHSP Balmer continuum before broadening, ``norm`` at the edge.

    Parameters
    ----------
    wave : array_like
        Rest-frame wavelengths in Angstrom.
    norm : float or jax.Array
        Flux density at the edge (any f_lambda unit; the output has the same unit).
    tau : float or jax.Array
        Optical depth at the edge; it scales as (wave / edge)^3.
    te : float
        Electron temperature in K.
    """
    wave = jnp.asarray(wave, dtype=jnp.float64)
    h_c_per_k_b = 1.439e8  # Angstrom K, the GRAHSP value
    safe_wave = jnp.maximum(wave, 1.0)
    bb = safe_wave**-5 / jnp.expm1(jnp.clip(h_c_per_k_b / (te * safe_wave), 1.0e-9, 700.0))
    bb_edge = BALMER_EDGE_A**-5 / jnp.expm1(h_c_per_k_b / (jnp.asarray(te, dtype=jnp.float64) * BALMER_EDGE_A))
    truncation = -jnp.expm1(-tau * (safe_wave / BALMER_EDGE_A) ** 3)
    truncation_edge = -jnp.expm1(-jnp.asarray(tau, dtype=jnp.float64))
    shape = bb / bb_edge * truncation / jnp.maximum(truncation_edge, 1.0e-30)
    return jnp.where(wave <= BALMER_EDGE_A, norm * shape, 0.0)


def balmer_continuum(wave, norm, tau, vel, *, te=BALMER_CONTINUUM_TE_K, extra_sigma_ln=0.0):
    """Render the broadened AGN Balmer continuum (f_lambda shape).

    Parameters
    ----------
    wave : array_like
        Rest-frame wavelengths in Angstrom. A 1-D grid is averaged over its
        pixels; other shapes are point-sampled.
    norm : float or jax.Array
        Flux density at the edge before broadening, in the output unit.
    tau : float or jax.Array
        Optical depth at the edge.
    vel : float or jax.Array
        Gaussian velocity sigma of the broadening in km/s (not a FWHM).
    te : float
        Electron temperature in K.
    extra_sigma_ln : float or jax.Array
        Extra Gaussian sigma in ln(wavelength), such as the instrumental
        resolution, added in quadrature.
    """
    wave = jnp.asarray(wave, dtype=jnp.float64)
    sigma_ln = jnp.sqrt(
        jnp.square(jnp.maximum(jnp.asarray(vel, dtype=jnp.float64), 1.0e-3) / C_KMS)
        + jnp.square(jnp.asarray(extra_sigma_ln, dtype=jnp.float64))
    )
    grid_wave = jnp.asarray(_GRID_WAVE)
    sharp = balmer_continuum_unbroadened(grid_wave, 1.0, tau, te)
    # Remove the straight line through the two ends so the periodic FFT sees no
    # jump; a straight line is unchanged by a symmetric Gaussian.
    x = jnp.asarray(_GRID_LN - _GRID_LN_MIN) / (_GRID_LN_MAX - _GRID_LN_MIN)
    ramp = sharp[0] + (sharp[-1] - sharp[0]) * x
    broadened = jnp.fft.irfft(jnp.fft.rfft(sharp - ramp) * _gaussian_transfer(sigma_ln), n=_GRID_SIZE) + ramp
    inside = _to_output_grid(wave, broadened)
    outside = balmer_continuum_unbroadened(wave, 1.0, tau, te)
    shape = jnp.where(wave < _GRID_WAVE[0], outside, inside)
    return norm * shape


# ---------------------------------------------------------------------------
# High-order Balmer series
# ---------------------------------------------------------------------------


def balmer_series_line_weights(flux_density="fnu", n_min=7):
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


@functools.lru_cache(maxsize=None)
def _balmer_series_comb(flux_density, n_min):
    """Fourier transform of the unit-scale delta comb of the series lines on the render grid.

    ``sum_k w_k exp(-2 pi i f x_k)`` over the series lines (weights from
    :func:`balmer_series_line_weights`, positions in ln(wavelength) from the grid start),
    complex128, shape ``(_GRID_SIZE // 2 + 1,)``. Read-only.
    """
    weights = balmer_series_line_weights(flux_density, n_min)
    comb = np.sum(weights[:, None] * np.exp(-2.0j * np.pi * _GRID_FREQ[None, :] * _LINE_OFFSET_LN[:, None]), axis=0)
    comb.setflags(write=False)
    return comb


def render_balmer_series(
    wave_rest,
    anchor_amp,
    anchor_dmu,
    anchor_sig,
    scale=1.0,
    *,
    flux_density="fnu",
    extra_sigma_ln=0.0,
    n_min=7,
):
    """Render the AGN high-order Balmer series (``n_min`` to 50) tied to broad H-beta.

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
        First upper level, from :func:`balmer_series_first_level`.

    Returns
    -------
    jax.Array
        The series on ``wave_rest``; zero outside 300-6000 Angstrom.
    """
    freq = jnp.asarray(_GRID_FREQ)
    # Delta comb at the exact line positions, transformed analytically. It depends only on
    # constants, so it is computed once (NumPy) and scaled here.
    comb = jnp.asarray(scale, dtype=jnp.float64) * jnp.asarray(_balmer_series_comb(flux_density, int(n_min)))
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
    fine = jnp.fft.irfft(comb * kernel, n=_GRID_SIZE) / _GRID_STEP
    # Keep only 5 sigma around the lines (the profile is below 4e-6 of its peak
    # beyond), so FFT round-off never leaks elsewhere and the series is exactly
    # linear in its amplitude. The support does not depend on the amplitude.
    used = jnp.asarray(balmer_series_line_weights(flux_density, n_min) > 0)
    line_ln = jnp.asarray(np.log(BALMER_SERIES_WAVE_A))
    reach = 5.0 * jnp.sqrt(jnp.max(var)) + jnp.max(jnp.abs(dmu))
    lo = jnp.min(jnp.where(used, line_ln, jnp.inf)) - reach
    hi = jnp.max(jnp.where(used, line_ln, -jnp.inf)) + reach
    grid_ln = jnp.asarray(_GRID_LN)
    fine = jnp.where((grid_ln >= lo) & (grid_ln <= hi), fine, 0.0)
    return _to_output_grid(wave_rest, fine)


def render_balmer_series_direct(wave_rest, anchor_amp, anchor_dmu, anchor_sig, scale=1.0, *, flux_density="fnu", n_min=7):
    """Reference implementation that sums one Gaussian per line and component (for tests)."""
    lnwave = np.log(np.asarray(wave_rest, dtype=float))
    weights = float(scale) * balmer_series_line_weights(flux_density, n_min)
    total = np.zeros_like(lnwave)
    for weight, line_ln in zip(weights, np.log(BALMER_SERIES_WAVE_A)):
        for amp, dmu, sig in zip(np.atleast_1d(anchor_amp), np.atleast_1d(anchor_dmu), np.atleast_1d(anchor_sig)):
            total += weight * amp * np.exp(-0.5 * ((lnwave - line_ln - dmu) / sig) ** 2)
    return total


def balmer_level(wave_a, tolerance=1.0e-3):
    """Return the upper level of the Balmer line at ``wave_a`` (vacuum or air), or None."""
    levels = np.arange(3, 200)
    vacuum = balmer_wavelength_vacuum(levels)
    wave_a = float(wave_a)
    rel = np.minimum(np.abs(vacuum / wave_a - 1.0), np.abs(vacuum / 1.000278 / wave_a - 1.0))
    best = int(np.argmin(rel))
    return int(levels[best]) if rel[best] < tolerance else None


def balmer_series_anchor(line_waves, broad_mask):
    """Find the broad H-beta components and the first series level of a line table.

    Parameters
    ----------
    line_waves : array_like
        Static nominal rest wavelengths (Angstrom) of the line components.
    broad_mask : array_like
        1 (or True) for broad components.

    Returns
    -------
    tuple or None
        ``(hbeta_indices, n_min)``: the indices of the broad H-beta components
        and the first upper level of the series, one above the highest broad
        Balmer line of the table (:func:`balmer_series_first_level`). None
        when the table has no broad H-beta.
    """
    waves = np.asarray(line_waves, dtype=float)
    broad = np.asarray(broad_mask, dtype=float) > 0
    levels = [balmer_level(wave) if is_broad else None for wave, is_broad in zip(waves, broad)]
    hbeta = np.asarray([index for index, level in enumerate(levels) if level == 4], dtype=int)
    if hbeta.size == 0:
        return None
    return hbeta, balmer_series_first_level(waves, broad)


def balmer_series_first_level(line_waves, broad_mask, minimum=NATIVE_SERIES_N_MIN):
    """Return the first series level: one above the highest broad Balmer line in the table.

    The level is at least ``minimum`` (6, H-delta), because the native
    (GRAHSP) line table, which extrapolates H-beta and H-gamma to photometry
    outside a spectrum, ends with H-gamma.
    """
    waves = np.asarray(line_waves, dtype=float)
    broad = np.asarray(broad_mask, dtype=float) > 0
    levels = [balmer_level(wave) for wave, is_broad in zip(waves, broad) if is_broad]
    levels = [level for level in levels if level is not None]
    return max([int(minimum) - 1, *levels]) + 1


def balmer_series_plan(component_waves, component_broad, table_waves, table_broad):
    """Decide how the series is anchored for one line table (static).

    Parameters
    ----------
    component_waves, component_broad : array_like
        Nominal rest wavelengths and broad flags of the fitted line components
        (after any coverage filtering).
    table_waves, table_broad : array_like
        The same for the full line table, before coverage filtering. The first
        series level comes from this table, so it does not change with the
        wavelength coverage of the data.

    Returns
    -------
    dict
        ``hbeta``: indices of the broad H-beta components, or None when the
        fit has no broad H-beta (then the series is tied to the Balmer
        continuum, see :func:`continuum_tied_series_anchor`); ``n_min``: first
        upper level of the series.
    """
    waves = np.asarray(component_waves, dtype=float)
    broad = np.asarray(component_broad, dtype=float) > 0
    hbeta = np.asarray(
        [i for i, (wave, is_broad) in enumerate(zip(waves, broad)) if is_broad and balmer_level(wave) == 4],
        dtype=int,
    )
    return {
        "hbeta": hbeta if hbeta.size else None,
        "n_min": balmer_series_first_level(table_waves, table_broad),
    }


def continuum_tied_series_anchor(continuum_edge_flambda, vel):
    """Return an f_lambda H-beta-equivalent anchor tied to the Balmer continuum.

    Used when the fit has no broad H-beta line (for example an optical
    spectrum at z > 1). The case-B series has a flat pseudo-continuum just
    redward of the limit, :data:`BALMER_SERIES_EDGE_DENSITY_PER_HBETA` times
    the H-beta flux per Angstrom. Setting that density equal to the
    unbroadened continuum at the edge (continuity at the Balmer limit) gives
    the H-beta-equivalent flux. The profile is one Gaussian with the Balmer
    continuum velocity sigma ``vel`` (km/s). The common scale factor then
    multiplies this anchor, as it multiplies the H-beta anchor otherwise.

    Returns
    -------
    tuple of jax.Array
        ``(amp, dmu, sig)`` of the single anchor Gaussian in ln(wavelength).
    """
    sig = jnp.maximum(jnp.asarray(vel, dtype=jnp.float64), 1.0) / C_KMS
    hbeta_flux = jnp.asarray(continuum_edge_flambda, dtype=jnp.float64) / BALMER_SERIES_EDGE_DENSITY_PER_HBETA
    amp = hbeta_flux / (jnp.sqrt(2.0 * jnp.pi) * sig * HBETA_VACUUM_A)
    return jnp.atleast_1d(amp), jnp.zeros(1, dtype=jnp.float64), jnp.atleast_1d(sig)


def hbeta_profile_from_components(amps, mus, ln_lambda0, sigs, hbeta_indices):
    """Slice the broad H-beta Gaussians (amplitude, offset, sigma) out of per-component arrays."""
    index = jnp.asarray(hbeta_indices, dtype=jnp.int32)
    amps = jnp.asarray(amps, dtype=jnp.float64)[..., index]
    offset = jnp.asarray(mus, dtype=jnp.float64)[..., index] - jnp.asarray(ln_lambda0, dtype=jnp.float64)[..., index]
    sigs = jnp.asarray(sigs, dtype=jnp.float64)[..., index]
    return amps, offset, sigs


__all__ = [
    "BALMER_EDGE_A",
    "BALMER_SERIES_CASE_B_RATIO",
    "BALMER_SERIES_LIMIT_A",
    "BALMER_SERIES_N_MAX",
    "BALMER_SERIES_SCALE_PRIOR_SIGMA",
    "BALMER_SERIES_UPPER_LEVELS",
    "BALMER_SERIES_WAVE_A",
    "balmer_continuum",
    "balmer_continuum_unbroadened",
    "balmer_level",
    "balmer_series_anchor",
    "balmer_series_first_level",
    "balmer_series_line_weights",
    "balmer_series_plan",
    "continuum_tied_series_anchor",
    "balmer_wavelength_vacuum",
    "render_balmer_series",
]
