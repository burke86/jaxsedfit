"""Redshifting, IGM and filter projection of rest-frame model spectra."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp

from ..context.bandpasses import _LINE_KERNEL_RADIUS, _rounded_filter_knot, _uniform_line_transmission
from ..context.build import ModelContext
from ..context.igm import _build_fixed_igm_jax as _igm_transmission
from .constants import C_KMS
from .dust import DustScreen, _screen_magnitudes


def _redshift_to_obs(rest_wave, rest_lum, obs_wave, redshift, luminosity_distance_m):
    """Project a rest-frame luminosity density to the observed frame.

    Parameters
    ----------
    rest_wave : jax.Array
        Rest-frame wavelengths in Angstrom, shape (n_wave,).
    rest_lum : jax.Array
        Rest-frame L_lambda in W/Angstrom, shape (n_wave,).
    obs_wave : jax.Array
        Observed-frame output wavelengths in Angstrom.
    redshift : float or jax.Array
        Source redshift.
    luminosity_distance_m : float or jax.Array
        Luminosity distance in meters.
    """
    wave_obs = rest_wave * (1.0 + redshift)
    flux_obs = rest_lum / (4.0 * jnp.pi * jnp.maximum(luminosity_distance_m, 1e-12) ** 2 * jnp.maximum(1.0 + redshift, 1e-8))
    return jnp.interp(obs_wave, wave_obs, flux_obs, left=0.0, right=0.0)


def _project_filters(obs_flux, packed_filters):
    """Project an observed-frame spectrum through prepared filters.

    The final f_lambda-to-mJy conversion uses each filter's pivot wavelength
    squared. Together with the energy-weighted transmission prepared by the
    filter loader, this is algebraically identical to CIGALE's direct F_nu
    integral.

    Parameters
    ----------
    obs_flux : jax.Array
        Observed f_lambda in W m^-2 Angstrom^-1 on the context observed grid.
    packed_filters : PackedFiltersJax
        Packed filter interpolation indices, weights, and transmissions.
    """
    interp_indices = packed_filters.interp_indices
    interp_weight = packed_filters.interp_weight
    transmission = packed_filters.transmission
    work_wave = packed_filters.work_wave
    effective_wavelength = packed_filters.effective_wavelength
    valid_mask = packed_filters.valid_mask

    left = obs_flux[interp_indices]
    right = obs_flux[interp_indices + 1]
    values = left * (1.0 - interp_weight) + right * interp_weight
    values = jnp.where(valid_mask, values, 0.0)
    weighted_trans = jnp.where(valid_mask, transmission, 0.0)
    weighted_wave = work_wave
    numer = jnp.trapezoid(values * weighted_trans, weighted_wave, axis=1)
    denom = jnp.maximum(jnp.trapezoid(weighted_trans, weighted_wave, axis=1), 1e-30)
    f_lambda = numer / denom
    return 1e-10 / 299792458.0 * 1e29 * effective_wavelength * effective_wavelength * f_lambda


def _can_use_fixed_filter_projection(context: ModelContext, cfg) -> bool:
    """Return whether cached fixed-z photometric projection matrices are valid.

    Parameters
    ----------
    context : ModelContext
        Preloaded model context (data, templates, caches, and fit config).
    cfg : FitConfig
        Fit configuration (normally ``context.fit_config``).
    """
    return bool(
        cfg.likelihood.use_fast_photometry_projection
        and not cfg.observation.fits_redshift
        and context.fixed_filter_projection_jax is not None
        and context.fixed_scalar_filter_projection_jax is not None
    )


def _project_rest_luminosity_filters(context: ModelContext, rest_lum):
    """Project fixed-redshift rest luminosity density directly into filter mJy.

    Parameters
    ----------
    context : ModelContext
        Preloaded model context (data, templates, caches, and fit config).
    rest_lum : jax.Array
        Rest-frame L_lambda in W/Angstrom on ``context.rest_wave_jax``, shape (n_wave,).
    """
    return context.fixed_filter_projection_jax @ rest_lum


def _interp_redshift_projection_matrix(redshift, grid, matrices):
    """Linearly interpolate a redshift-tabulated projection matrix.

    Parameters
    ----------
    redshift : float or jax.Array
        Source redshift.
    grid : jax.Array
        Increasing redshift grid, shape (n_z,).
    matrices : jax.Array
        Projection matrices tabulated on ``grid``, shape (n_z, ...).
    """
    z = jnp.asarray(redshift, dtype=jnp.float64)
    idx_hi = jnp.searchsorted(grid, z, side="right")
    idx_hi = jnp.clip(idx_hi, 1, grid.shape[0] - 1)
    idx_lo = idx_hi - 1
    z_lo = grid[idx_lo]
    z_hi = grid[idx_hi]
    weight = jnp.clip((z - z_lo) / jnp.maximum(z_hi - z_lo, 1.0e-30), 0.0, 1.0)
    return matrices[idx_lo] * (1.0 - weight) + matrices[idx_hi] * weight


def _can_use_redshift_filter_projection(context: ModelContext, cfg) -> bool:
    """Return whether cached variable-redshift photometric matrices are valid.

    Parameters
    ----------
    context : ModelContext
        Preloaded model context (data, templates, caches, and fit config).
    cfg : FitConfig
        Fit configuration (normally ``context.fit_config``).
    """
    return bool(
        cfg.likelihood.use_redshift_projection_cache
        and cfg.observation.fits_redshift
        and context.redshift_projection_cache_jax is not None
    )


def _project_redshift_luminosity_filters(context: ModelContext, rest_lum, redshift):
    """Project rest luminosity density through redshift-interpolated matrices.

    Parameters
    ----------
    context : ModelContext
        Preloaded model context (data, templates, caches, and fit config).
    rest_lum : jax.Array
        Rest-frame L_lambda in W/Angstrom on ``context.rest_wave_jax``, shape (n_wave,).
    redshift : float or jax.Array
        Source redshift.
    """
    cache = context.redshift_projection_cache_jax
    matrix = _interp_redshift_projection_matrix(redshift, cache.redshift_grid, cache.filter_projection)
    return matrix @ rest_lum


def _local_line_gaussian_grid(line_wave, line_lumin, width_kms, *, n_local: int = 9):
    """Evaluate CIGALE-style line profiles on per-line local grids.

    Parameters
    ----------
    line_wave : jax.Array
        Rest-frame line centre wavelengths in Angstrom, shape (n_lines,).
    line_lumin : jax.Array
        Per-line GRAHSP amplitudes in W/Angstrom (L_lambda-scaled), shape (n_lines,).
    width_kms : float or jax.Array
        Line FWHM in km/s shared by all lines.
    n_local : int
        Number of local grid points per line (spanning +/-3 FWHM).
    """
    line_wave = jnp.asarray(line_wave, dtype=jnp.float64)
    line_lumin = jnp.asarray(line_lumin, dtype=jnp.float64)
    offsets = jnp.linspace(-3.0, 3.0, int(n_local), dtype=jnp.float64)
    fwhm_wave = jnp.maximum(line_wave * (width_kms * 1000.0) / 299792458.0, 1.0e-8)
    sigma = fwhm_wave / (2.0 * jnp.sqrt(2.0 * jnp.log(2.0)))
    wave = line_wave[:, None] + offsets[None, :] * fwhm_wave[:, None]
    z = (wave - line_wave[:, None]) / jnp.maximum(sigma[:, None], 1.0e-12)
    norm = 5100.0 / jnp.sqrt(jnp.pi * sigma * sigma)
    lumin = line_lumin[:, None] * jnp.exp(-0.5 * z * z) * norm[:, None]
    return wave, lumin


def _local_flux_conserving_line_grid(line_wave, line_lumin, width_kms, *, n_local: int = 9):
    """Evaluate integrated-luminosity line profiles on per-line local grids.

    Parameters
    ----------
    line_wave : jax.Array
        Rest-frame line centre wavelengths in Angstrom, shape (n_lines,).
    line_lumin : jax.Array
        Integrated line luminosities in W, shape (n_lines,).
    width_kms : float or jax.Array
        Line FWHM in km/s shared by all lines.
    n_local : int
        Number of local grid points per line (spanning +/-3 FWHM).
    """
    line_wave = jnp.asarray(line_wave, dtype=jnp.float64)
    line_lumin = jnp.asarray(line_lumin, dtype=jnp.float64)
    offsets = jnp.linspace(-3.0, 3.0, int(n_local), dtype=jnp.float64)
    fwhm_wave = jnp.maximum(line_wave * jnp.asarray(width_kms, dtype=jnp.float64) / C_KMS, 1.0e-8)
    sigma = fwhm_wave / (2.0 * jnp.sqrt(2.0 * jnp.log(2.0)))
    wave = jnp.maximum(line_wave[:, None] + offsets[None, :] * fwhm_wave[:, None], 1.0e-6)
    z = (wave - line_wave[:, None]) / jnp.maximum(sigma[:, None], 1.0e-12)
    norm = 1.0 / jnp.maximum(sigma * jnp.sqrt(2.0 * jnp.pi), 1.0e-30)
    lumin = line_lumin[:, None] * jnp.exp(-0.5 * z * z) * norm[:, None]
    return wave, lumin


def _igm_transmission_at_redshift(context: ModelContext, redshift):
    """Return the IGM transmission on the rest grid at a sampled redshift.

    Interpolates the preload table linearly in redshift when it exists, else evaluates
    the exact model.
    """
    table = context.igm_redshift_table_jax
    if table is None:
        return _igm_transmission(context.igm_cache_jax, redshift)
    n_z = table.table.shape[0]
    pos = jnp.clip((jnp.asarray(redshift, dtype=jnp.float64) - table.z0) / table.dz, 0.0, n_z - 1.0)
    idx = jnp.clip(jnp.floor(pos).astype(jnp.int32), 0, n_z - 2)
    frac = pos - idx
    values = table.table[idx] * (1.0 - frac) + table.table[idx + 1] * frac
    return jnp.ones_like(context.rest_wave_jax).at[table.columns].set(values)


def _packed_filter_transmission(curves, obs_wave):
    """Convolve each zero-extended linear passband with a unit-area triangle.

    The half-width is 1/8 of a sample interval. Only the nearest knot can
    contribute a corner, so the convolution is analytic with three gathers.
    It preserves area and bounds, agrees with linear interpolation outside
    the rounded corners, and is C1 even at nonzero passband endpoints.
    """
    obs_wave = jnp.asarray(obs_wave, dtype=jnp.float64)
    x = obs_wave.reshape(1, -1)
    if curves.wave.shape[0] == 0:
        return jnp.zeros((0,) + obs_wave.shape, dtype=obs_wave.dtype)

    if curves.uniform_transmission is not None:
        return _uniform_line_transmission(
            obs_wave, curves.uniform_wave0, curves.uniform_dwave,
            curves.uniform_last_index, curves.uniform_transmission, xp=jnp,
        )

    # Native grids may be irregular and padded. Keep a constant kernel
    # width per filter so the integrated response is unchanged.
    wave = curves.wave
    table = curves.transmission
    last = jnp.sum(curves.valid_mask, axis=1, keepdims=True, dtype=jnp.int32) - 1
    valid = curves.valid_mask[:, 1:]
    midpoints = jnp.where(valid, 0.5 * (wave[:, :-1] + wave[:, 1:]), jnp.inf)
    idx = jnp.minimum(jax.vmap(lambda row: jnp.searchsorted(row, x[0]))(midpoints), last)
    center = jnp.take_along_axis(wave, idx, axis=1)
    delta = x - center
    spacing = jnp.diff(wave)
    steps = jnp.where(valid & (spacing > 0), spacing, jnp.inf)
    half_width = _LINE_KERNEL_RADIUS * jnp.min(steps, axis=1, keepdims=True, initial=jnp.inf)
    left_step = jnp.where(idx > 0, center - jnp.take_along_axis(wave, jnp.maximum(idx - 1, 0), axis=1), 1.0)
    right_step = jnp.where(idx < last, jnp.take_along_axis(wave, jnp.minimum(idx + 1, last), axis=1) - center, 1.0)

    trans = _rounded_filter_knot(table, idx, last, delta, half_width, left_step, right_step, xp=jnp)
    return trans.reshape((table.shape[0],) + obs_wave.shape)


def _project_local_grid_filters(context: ModelContext, obs_line_wave, flux_lambda):
    """Project local line grids (n_lines, n_local) of f_lambda through every packed filter, in mJy."""
    curves = context.packed_filter_curves_jax
    trans = _packed_filter_transmission(curves, obs_line_wave)
    numer = jnp.sum(jnp.trapezoid(trans * flux_lambda[None], obs_line_wave[None], axis=-1), axis=-1)
    f_lambda = numer / jnp.maximum(curves.denom, 1.0e-30)
    eff_wave = context.filter_effective_wavelength_jax
    return 1.0e-10 / 299792458.0 * 1.0e29 * eff_wave * eff_wave * f_lambda


def _project_local_line_filters(
    context: ModelContext,
    line_wave,
    line_lumin,
    width_kms,
    ebv_total,
    redshift,
    luminosity_distance_m,
    igm,
):
    """Project Gaussian line emission through filters using local line grids.

    Parameters
    ----------
    context : ModelContext
        Preloaded model context (data, templates, caches, and fit config).
    line_wave : jax.Array
        Rest-frame line centre wavelengths in Angstrom, shape (n_lines,).
    line_lumin : jax.Array
        Per-line GRAHSP amplitudes in W/Angstrom (L_lambda-scaled), shape (n_lines,).
    width_kms : float or jax.Array
        Line FWHM in km/s shared by all lines.
    ebv_total : float, jax.Array or DustScreen
        Total E(B-V) in magnitudes seen by the lines, or a ``DustScreen`` for the Noll
        host curve.
    redshift : float or jax.Array
        Source redshift.
    luminosity_distance_m : float or jax.Array
        Luminosity distance in meters.
    igm : jax.Array
        IGM transmission on ``context.rest_wave_jax``, shape (n_wave,).
    """
    line_lumin = jnp.asarray(line_lumin, dtype=jnp.float64)
    rest_line_wave, rest_lumin = _local_line_gaussian_grid(line_wave, line_lumin, width_kms)
    rest_line_wave = jnp.maximum(rest_line_wave, 1.0e-6)
    redshift = jnp.asarray(redshift, dtype=jnp.float64)
    luminosity_distance_m = jnp.asarray(luminosity_distance_m, dtype=jnp.float64)
    distance_scale = 4.0 * jnp.pi * jnp.maximum(luminosity_distance_m, 1.0e-12) ** 2 * jnp.maximum(1.0 + redshift, 1.0e-8)
    obs_line_wave = rest_line_wave * (1.0 + redshift)
    igm = jnp.interp(rest_line_wave, context.rest_wave_jax, igm, left=0.0, right=0.0)
    attenuation_factor = 10 ** (_screen_magnitudes(ebv_total, rest_line_wave) / -2.5)
    flux_lambda = rest_lumin * attenuation_factor * igm / distance_scale
    return _project_local_grid_filters(context, obs_line_wave, flux_lambda)


def _project_integrated_local_line_filters(
    context: ModelContext,
    line_wave,
    line_lumin,
    width_kms,
    ebv_total,
    redshift,
    luminosity_distance_m,
    igm,
    *,
    spectral_state=None,
    spectral_component_cfg=None,
):
    """Project integrated line luminosities through filters on local grids.

    Parameters
    ----------
    context : ModelContext
        Preloaded model context (data, templates, caches, and fit config).
    line_wave : jax.Array
        Rest-frame line centre wavelengths in Angstrom, shape (n_lines,).
    line_lumin : jax.Array
        Integrated line luminosities in W, shape (n_lines,).
    width_kms : float or jax.Array
        Line FWHM in km/s shared by all lines.
    ebv_total : float, jax.Array or DustScreen
        Total E(B-V) in magnitudes seen by the lines, or a ``DustScreen`` for the Noll
        host curve.
    redshift : float or jax.Array
        Source redshift.
    luminosity_distance_m : float or jax.Array
        Luminosity distance in meters.
    igm : jax.Array
        IGM transmission on ``context.rest_wave_jax``, shape (n_wave,).
    spectral_state : dict[str, Any], optional
        Sampled joint spectral-feature state. With ``spectral_component_cfg``, applies
        the BAL absorption transmission to the lines.
    spectral_component_cfg : SpectralComponentConfig, optional
        Spectral-feature configuration used to render the BAL transmission.
    """
    rest_line_wave, rest_lumin = _local_flux_conserving_line_grid(line_wave, line_lumin, width_kms)
    redshift = jnp.asarray(redshift, dtype=jnp.float64)
    luminosity_distance_m = jnp.asarray(luminosity_distance_m, dtype=jnp.float64)
    distance_scale = 4.0 * jnp.pi * jnp.maximum(luminosity_distance_m, 1.0e-12) ** 2 * jnp.maximum(1.0 + redshift, 1.0e-8)
    obs_line_wave = rest_line_wave * (1.0 + redshift)
    igm_local = jnp.interp(rest_line_wave, context.rest_wave_jax, igm, left=0.0, right=0.0)
    attenuation_factor = 10 ** (_screen_magnitudes(ebv_total, rest_line_wave) / -2.5)
    flux_lambda = rest_lumin * attenuation_factor * igm_local / distance_scale
    if spectral_state is not None and spectral_component_cfg is not None:
        from ..spectral.api import render_joint_feature_state

        bal_only_cfg = replace(
            spectral_component_cfg,
            use_lines=False,
            use_feii=False,
            use_balmer_continuum=False,
            custom_line_components=(),
        )
        flux_lambda = flux_lambda * render_joint_feature_state(
            obs_line_wave,
            redshift,
            spectral_state,
            config=bal_only_cfg,
        )["bal_transmission"]
    return _project_local_grid_filters(context, obs_line_wave, flux_lambda)


def _local_integrated_line_obs_sed(
    context: ModelContext,
    line_wave,
    line_lumin,
    width_kms,
    ebv_total,
    redshift,
    luminosity_distance_m,
    igm,
    *,
    spectral_state=None,
    spectral_component_cfg=None,
):
    """Return observed-frame local-grid wavelengths and F_lambda for lines.

    Parameters
    ----------
    context : ModelContext
        Preloaded model context (data, templates, caches, and fit config).
    line_wave : jax.Array
        Rest-frame line centre wavelengths in Angstrom, shape (n_lines,).
    line_lumin : jax.Array
        Integrated line luminosities in W, shape (n_lines,).
    width_kms : float or jax.Array
        Line FWHM in km/s shared by all lines.
    ebv_total : float, jax.Array or DustScreen
        Total E(B-V) in magnitudes seen by the lines, or a ``DustScreen`` for the Noll
        host curve.
    redshift : float or jax.Array
        Source redshift.
    luminosity_distance_m : float or jax.Array
        Luminosity distance in meters.
    igm : jax.Array
        IGM transmission on ``context.rest_wave_jax``, shape (n_wave,).
    spectral_state : dict[str, Any], optional
        Sampled joint spectral-feature state. With ``spectral_component_cfg``, applies
        the BAL absorption transmission to the lines.
    spectral_component_cfg : SpectralComponentConfig, optional
        Spectral-feature configuration used to render the BAL transmission.
    """
    rest_line_wave, rest_lumin = _local_flux_conserving_line_grid(line_wave, line_lumin, width_kms)
    redshift = jnp.asarray(redshift, dtype=jnp.float64)
    luminosity_distance_m = jnp.asarray(luminosity_distance_m, dtype=jnp.float64)
    distance_scale = 4.0 * jnp.pi * jnp.maximum(luminosity_distance_m, 1.0e-12) ** 2 * jnp.maximum(1.0 + redshift, 1.0e-8)
    obs_line_wave = rest_line_wave * (1.0 + redshift)
    igm_local = jnp.interp(rest_line_wave, context.rest_wave_jax, igm, left=0.0, right=0.0)
    attenuation_factor = 10 ** (_screen_magnitudes(ebv_total, rest_line_wave) / -2.5)
    flux_lambda = rest_lumin * attenuation_factor * igm_local / distance_scale
    if spectral_state is not None and spectral_component_cfg is not None:
        from ..spectral.api import render_joint_feature_state

        bal_only_cfg = replace(
            spectral_component_cfg,
            use_lines=False,
            use_feii=False,
            use_balmer_continuum=False,
            custom_line_components=(),
        )
        flux_lambda = flux_lambda * render_joint_feature_state(
            obs_line_wave,
            redshift,
            spectral_state,
            config=bal_only_cfg,
        )["bal_transmission"]
    separator = jnp.full((obs_line_wave.shape[0], 1), jnp.nan, dtype=jnp.float64)
    obs_plot = jnp.concatenate([obs_line_wave, separator], axis=1)
    flux_plot = jnp.concatenate([flux_lambda, separator], axis=1)
    return jnp.ravel(obs_plot), jnp.ravel(flux_plot)


def _interpolate_width_cache(width_kms, grid, *tables):
    """Shape-preserving cubic Hermite interpolation on the uniform log-width grid.

    The harmonic mean of adjacent increments gives the knot tangent in
    cell units. Repeated edge samples impose zero slopes at both ends,
    matching the constant extension outside the cache.
    """
    log_width = jnp.log(jnp.maximum(jnp.asarray(width_kms, dtype=jnp.float64), 1.0e-12))
    hi = jnp.clip(jnp.searchsorted(grid, log_width, side="right"), 1, grid.shape[0] - 1)
    lo = hi - 1
    t = jnp.clip((log_width - grid[lo]) / jnp.maximum(grid[hi] - grid[lo], 1.0e-30), 0.0, 1.0)
    u = 1.0 - t

    def tangent(a, b):
        same = ((a > 0.0) & (b > 0.0)) | ((a < 0.0) & (b < 0.0))
        return jnp.where(same, 2.0 * a * (b / jnp.where(same, a + b, 1.0)), 0.0)

    def interpolate(table):
        left, right = table[lo], table[hi]
        delta = right - left
        m0 = tangent(left - table[jnp.maximum(lo - 1, 0)], delta)
        m1 = tangent(delta, table[jnp.minimum(hi + 1, grid.shape[0] - 1)] - right)
        return u * u * ((1.0 + 2.0 * t) * left + t * m0) + t * t * ((1.0 + 2.0 * u) * right - u * m1)

    return tuple(interpolate(table) for table in tables)


def _interp_fixed_local_line_terms(width_kms, cache):
    """Interpolate the AGN or nebular cache at the sampled FWHM in km/s."""
    return _interpolate_width_cache(
        width_kms, cache.log_width_grid, cache.profile_norm, cache.attenuation_curve, cache.projection_weight,
    )


def _interp_fixed_local_line_rest_wave(width_kms, cache):
    """Interpolate rest wavelengths using the same rule as the other cache terms."""
    return _interpolate_width_cache(width_kms, cache.log_width_grid, cache.rest_line_wave)[0]


def _project_fixed_cached_local_line_filters(context: ModelContext, line_lumin, width_kms, ebv_total):
    """Project local AGN lines with fixed-z cached filter overlap terms.

    Parameters
    ----------
    context : ModelContext
        Preloaded model context (data, templates, caches, and fit config).
    line_lumin : jax.Array
        Per-line GRAHSP amplitudes in W/Angstrom (L_lambda-scaled), shape (n_lines,).
    width_kms : float or jax.Array
        Line FWHM in km/s shared by all lines.
    ebv_total : float, jax.Array or DustScreen
        Total E(B-V) in magnitudes seen by the lines, or a ``DustScreen`` for the Noll
        host curve.
    """
    cache = context.fixed_local_line_projection_cache_jax
    profile_norm, attenuation_curve, projection_weight = _interp_fixed_local_line_terms(width_kms, cache)
    rest_line_wave = _interp_fixed_local_line_rest_wave(width_kms, cache) if isinstance(ebv_total, DustScreen) else None
    attenuation_factor = 10 ** (_screen_magnitudes(ebv_total, rest_line_wave, attenuation_curve) / -2.5)
    line_flux_density = jnp.asarray(line_lumin, dtype=jnp.float64)[:, None] * profile_norm * attenuation_factor
    return jnp.sum(projection_weight * line_flux_density[None, :, :], axis=(1, 2))


def _project_fixed_cached_local_nebular_line_filters(context: ModelContext, line_lumin, width_kms, ebv_total):
    """Project local nebular lines with fixed-z cached filter overlap terms.

    Parameters
    ----------
    context : ModelContext
        Preloaded model context (data, templates, caches, and fit config).
    line_lumin : jax.Array
        Integrated line luminosities in W, shape (n_lines,).
    width_kms : float or jax.Array
        Line FWHM in km/s shared by all lines.
    ebv_total : float, jax.Array or DustScreen
        Total E(B-V) in magnitudes seen by the lines, or a ``DustScreen`` for the Noll
        host curve.
    """
    cache = context.fixed_local_nebular_line_projection_cache_jax
    profile_norm, attenuation_curve, projection_weight = _interp_fixed_local_line_terms(width_kms, cache)
    rest_line_wave = _interp_fixed_local_line_rest_wave(width_kms, cache) if isinstance(ebv_total, DustScreen) else None
    attenuation_factor = 10 ** (_screen_magnitudes(ebv_total, rest_line_wave, attenuation_curve) / -2.5)
    line_flux_density = jnp.asarray(line_lumin, dtype=jnp.float64)[:, None] * profile_norm * attenuation_factor
    return jnp.sum(projection_weight * line_flux_density[None, :, :], axis=(1, 2))
