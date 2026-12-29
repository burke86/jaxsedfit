"""Redshifting, IGM and filter projection of rest-frame model spectra."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp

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
    """Return every packed filter's transmission at ``obs_wave``, shape (n_filters,) + obs_wave.shape."""
    obs_wave = jnp.asarray(obs_wave, dtype=jnp.float64)
    if curves.uniform_transmission is None:
        return jax.vmap(lambda w, t: jnp.interp(obs_wave, w, t, left=0.0, right=0.0))(curves.wave, curves.transmission)
    n_grid = curves.uniform_transmission.shape[1]
    pos = (obs_wave.reshape(-1)[None, :] - curves.uniform_wave0[:, None]) / curves.uniform_dwave[:, None]
    idx = jnp.clip(jnp.floor(pos).astype(jnp.int32), 0, n_grid - 2)
    frac = pos - idx
    lo = jnp.take_along_axis(curves.uniform_transmission, idx, axis=1)
    hi = jnp.take_along_axis(curves.uniform_transmission, idx + 1, axis=1)
    inside = (pos >= 0.0) & (pos <= curves.uniform_last_index[:, None])
    trans = jnp.where(inside, lo + (hi - lo) * frac, 0.0)
    return trans.reshape((-1,) + obs_wave.shape)


def _project_local_grid_filters(context: ModelContext, obs_line_wave, flux_lambda, *, return_per_line=False):
    """Project local line grids (n_lines, n_local) through every packed filter, in mJy.

    Optionally return the individual transmitted line contributions (n_filters,
    n_lines) alongside the unchanged total.
    """
    curves = context.packed_filter_curves_jax
    trans = _packed_filter_transmission(curves, obs_line_wave)
    numer_by_line = jnp.trapezoid(trans * flux_lambda[None], obs_line_wave[None], axis=-1)
    denom = jnp.maximum(curves.denom, 1.0e-30)
    eff_wave = context.filter_effective_wavelength_jax
    conversion = 1.0e-10 / 299792458.0 * 1.0e29 * eff_wave * eff_wave
    total = conversion * (jnp.sum(numer_by_line, axis=-1) / denom)
    if return_per_line:
        return total, conversion[:, None] * (numer_by_line / denom[:, None])
    return total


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
    return_per_line=False,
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
    return _project_local_grid_filters(
        context, obs_line_wave, flux_lambda, return_per_line=return_per_line
    )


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


def _interp_fixed_local_line_terms(width_kms, cache):
    """Interpolate cached fixed-z local line projection terms in log width.

    Parameters
    ----------
    width_kms : float or jax.Array
        Line FWHM in km/s shared by all lines.
    cache : FixedLocalLineProjectionCacheJax
        Fixed-z local line terms tabulated over log width (AGN or nebular).
    """
    log_width = jnp.log(jnp.maximum(jnp.asarray(width_kms, dtype=jnp.float64), 1.0e-12))
    grid = cache.log_width_grid
    idx_hi = jnp.searchsorted(grid, log_width, side="right")
    idx_hi = jnp.clip(idx_hi, 1, grid.shape[0] - 1)
    idx_lo = idx_hi - 1
    w = jnp.clip((log_width - grid[idx_lo]) / jnp.maximum(grid[idx_hi] - grid[idx_lo], 1.0e-30), 0.0, 1.0)
    profile_norm = cache.profile_norm[idx_lo] * (1.0 - w) + cache.profile_norm[idx_hi] * w
    attenuation_curve = cache.attenuation_curve[idx_lo] * (1.0 - w) + cache.attenuation_curve[idx_hi] * w
    projection_weight = cache.projection_weight[idx_lo] * (1.0 - w) + cache.projection_weight[idx_hi] * w
    return profile_norm, attenuation_curve, projection_weight


def _interp_fixed_local_line_rest_wave(width_kms, cache):
    """Interpolate the cached local line rest wavelengths in log width (same weights as the terms)."""
    log_width = jnp.log(jnp.maximum(jnp.asarray(width_kms, dtype=jnp.float64), 1.0e-12))
    grid = cache.log_width_grid
    idx_hi = jnp.clip(jnp.searchsorted(grid, log_width, side="right"), 1, grid.shape[0] - 1)
    idx_lo = idx_hi - 1
    w = jnp.clip((log_width - grid[idx_lo]) / jnp.maximum(grid[idx_hi] - grid[idx_lo], 1.0e-30), 0.0, 1.0)
    return cache.rest_line_wave[idx_lo] * (1.0 - w) + cache.rest_line_wave[idx_hi] * w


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
