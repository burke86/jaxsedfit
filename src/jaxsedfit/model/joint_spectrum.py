"""Spectral data handling inside the joint photometry + spectrum SED model."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..context.build import ModelContext
from ..context.spectral_data import spectral_coverage_rest
from .agn import _shift_and_broaden_single_spectrum_lnlam
from .constants import (
    BALMER_VEL_KMS_MAX,
    C_KMS,
    DEFAULT_BALMER_VEL_KMS,
    DEFAULT_BROAD_LINE_WIDTH_KMS,
    DEFAULT_NARROW_LINE_WIDTH_KMS,
    FEII_FWHM_KMS_MAX,
    FEII_SHIFT_MAX,
)
from .dust import _screen_magnitudes
from .photometry import _project_local_grid_filters


def _spectrum_continuum_log_pivot(
    continuum_fluxes,
    observed_fluxes,
    mask,
    spectrum_index,
    n_spectra,
):
    """Return a smooth per-spectrum log continuum-to-data RMS ratio.

    The ratio is evaluated before the instrumental spectrum scale is applied.
    Reparameterizing ``log_spectrum_scale`` by this offset makes the scaled
    continuum RMS a direct NUTS coordinate while preserving the original prior
    and likelihood exactly. Squared broad averages avoid medians, extrema,
    parameter-dependent masks, and positivity clips.
    """
    continuum_fluxes = jnp.nan_to_num(
        jnp.asarray(continuum_fluxes, dtype=jnp.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    observed_fluxes = jnp.nan_to_num(
        jnp.asarray(observed_fluxes, dtype=jnp.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    mask = jnp.asarray(mask, dtype=bool)
    spectrum_index = jnp.asarray(spectrum_index, dtype=jnp.int32)
    offsets = []
    for index in range(int(n_spectra)):
        use = mask & (spectrum_index == index)
        count = jnp.maximum(jnp.sum(use), 1)
        model_mean_square = jnp.sum(
            jnp.where(use, continuum_fluxes**2, 0.0)
        ) / count
        observed_mean_square = jnp.sum(
            jnp.where(use, observed_fluxes**2, 0.0)
        ) / count
        # This data-scaled floor only handles an all-zero edge case; in an
        # ordinary fit it is many orders of magnitude below either RMS.
        floor_square = jnp.maximum(observed_mean_square * 1.0e-24, 1.0e-60)
        offsets.append(
            0.5
            * (
                jnp.log(model_mean_square + floor_square)
                - jnp.log(observed_mean_square + floor_square)
            )
        )
    result = jnp.stack(offsets)
    return result[0] if int(n_spectra) == 1 else result


def _flambda_to_mjy(wave_obs, flux_lambda):
    """Convert internal f_lambda values on an observed wavelength grid to mJy.

    Parameters
    ----------
    wave_obs : jax.Array
        Observed-frame wavelengths in Angstrom.
    flux_lambda : jax.Array
        f_lambda in W m^-2 Angstrom^-1 on ``wave_obs``.
    """
    return 1.0e-10 / 299792458.0 * 1.0e29 * wave_obs * wave_obs * flux_lambda


def _fixed_spectral_line_coverage_rest(context: ModelContext, cfg: FitConfig) -> tuple[float, float] | None:
    """Return fixed-redshift rest coverage for the shared tied-line table.

    ``cfg.agn.line_activation_rest`` replaces the spectral coverage when set.

    Parameters
    ----------
    context : ModelContext
        Preloaded model context (data, templates, caches, and fit config).
    cfg : FitConfig
        Fit configuration (normally ``context.fit_config``).
    """
    if cfg.observation.fits_redshift:
        return None
    if cfg.agn.line_activation_rest is not None:
        return tuple(cfg.agn.line_activation_rest)
    return spectral_coverage_rest(
        context.spec_wave_obs, context.spec_mask, cfg.observation.redshift, cfg.agn.line_coverage_margin_kms
    )


def _spectral_line_mask_coverage_rest(context: ModelContext, cfg: FitConfig):
    """Return the spectral coverage that masks a fixed line table, or None.

    Only set with ``cfg.agn.line_activation_rest``; the value comes from the context
    so it can differ between the objects of a batched fit.
    """
    if cfg.observation.fits_redshift or cfg.agn.line_activation_rest is None:
        return None
    return context.spec_line_coverage_rest


def _photometric_agn_line_mask(context: ModelContext, cfg: FitConfig, line_wave, redshift):
    """Mask native AGN SED lines to those not covered by spectroscopy.

    Parameters
    ----------
    context : ModelContext
        Preloaded model context (data, templates, caches, and fit config).
    cfg : FitConfig
        Fit configuration (normally ``context.fit_config``).
    line_wave : jax.Array
        Rest-frame line centre wavelengths in Angstrom, shape (n_lines,).
    redshift : float or jax.Array
        Source redshift.
    """
    spectral_cfg = cfg.agn
    if (
        not bool(cfg.spectroscopy_list)
        or not bool(spectral_cfg.fit_lines)
        or not context.spec_has_data
    ):
        return jnp.ones_like(line_wave)

    spec_wave = jnp.asarray(context.spec_wave_obs, dtype=jnp.float64)
    spec_mask = jnp.asarray(context.spec_mask, dtype=bool)
    valid = spec_mask & jnp.isfinite(spec_wave) & (spec_wave > 0.0)
    spec_min = jnp.min(jnp.where(valid, spec_wave, jnp.inf))
    spec_max = jnp.max(jnp.where(valid, spec_wave, -jnp.inf))
    margin = jnp.asarray(max(float(spectral_cfg.line_coverage_margin_kms), 0.0) / C_KMS, dtype=jnp.float64)
    line_obs = jnp.asarray(line_wave, dtype=jnp.float64) * jnp.maximum(1.0 + redshift, 1.0e-8)
    coverage_min = spec_min * (1.0 - margin)
    coverage_max = spec_max * (1.0 + margin)
    if not cfg.observation.fits_redshift:
        covered = (line_obs >= coverage_min) & (line_obs <= coverage_max)
        return jnp.where(covered, 0.0, 1.0)

    transition = jnp.maximum(margin * 0.5 * (spec_min + spec_max) / 6.0, 1.0e-3)
    covered_weight = jax.nn.sigmoid((line_obs - coverage_min) / transition) * jax.nn.sigmoid(
        (coverage_max - line_obs) / transition
    )
    return 1.0 - covered_weight


def _spectral_instrumental_sigma_ln(context):
    """Return each spectral pixel's instrumental sigma in ln(wavelength), or None.

    Built from the per-spectrum ``SpectroscopyData.resolving_power``; pixels of
    spectra without a resolving power get zero (no convolution). In a batched fit
    whose objects have different resolving powers the result is traced.
    """
    spectrum_index = np.asarray(context.spec_spectrum_index, dtype=int)
    if isinstance(context.spec_resolving_power, jax.core.Tracer):
        pixel_r = context.spec_resolving_power[np.clip(spectrum_index, 0, context.spec_resolving_power.shape[0] - 1)]
        valid = jnp.isfinite(pixel_r) & (pixel_r > 0.0)
        return jnp.where(valid, 1.0 / (2.354820045 * jnp.where(valid, pixel_r, 1.0)), 0.0)
    resolving_power = np.asarray(context.spec_resolving_power, dtype=float)
    if resolving_power.size == 0 or spectrum_index.size == 0:
        return None
    pixel_r = resolving_power[np.clip(spectrum_index, 0, resolving_power.size - 1)]
    valid = np.isfinite(pixel_r) & (pixel_r > 0.0)
    if not np.any(valid):
        return None
    return np.where(valid, 1.0 / (2.354820045 * np.where(valid, pixel_r, 1.0)), 0.0)


# A nebular line farther than this from every spectral pixel, in ln(wavelength), adds exactly
# 0.0 to the pixels: 40 Gaussian sigmas (exp(-800) underflows to 0.0), plus the largest
# velocity shift the stellar-velocity prior allows (see _gal_velocity_allowance_kms).
_NEBULAR_LINE_REACH_SIGMA = 40.0
# Gaussian velocity priors are bounded at this many standard deviations (unreachable).
_NEBULAR_VELOCITY_PRIOR_SIGMAS = 50.0


def _gal_velocity_allowance_kms(cfg):
    """Largest |gal_v_kms| the stellar-velocity prior can produce, or None if unbounded.

    0 without host kinematics. A bounded support gives its largest absolute bound; a
    Normal prior gives |loc| + 50 scale. Any other unbounded prior returns None.
    """
    import numpyro.distributions as dist

    from .priors import _prior_distribution

    if not bool(cfg.galaxy.fit_host and cfg.galaxy.fit_host_kinematics):
        return 0.0
    prior = _prior_distribution(cfg.prior_config.to_mapping(), "gal_v_kms", dist.Normal(0.0, 150.0))
    support = getattr(prior, "support", None)
    low = getattr(support, "lower_bound", None)
    high = getattr(support, "upper_bound", None)
    try:
        bounds = [float(np.max(np.abs(np.asarray(b, dtype=float)))) for b in (low, high)]
    except (TypeError, ValueError, jax.errors.ConcretizationTypeError):
        return None
    if all(np.isfinite(b) for b in bounds):
        return max(bounds)
    if type(prior) is dist.Normal:
        loc, scale = np.asarray(prior.loc, dtype=float), np.asarray(prior.scale, dtype=float)
        return float(np.max(np.abs(loc) + _NEBULAR_VELOCITY_PRIOR_SIGMAS * scale))
    return None


def _nebular_lines_reaching_spectrum(context, sigma_inst_ln):
    """Static indices of the nebular lines that can reach the spectral pixels, or None.

    Only for a fixed redshift, the fixed (unsampled) nebular line width, a bounded
    stellar-velocity prior and static (untraced) inputs; otherwise every line is kept.
    Dropping the other lines changes the pixels by exactly zero.
    """
    cfg = context.fit_config
    if cfg.observation.fits_redshift or "nebular_lines_width" in cfg.prior_config.to_mapping():
        return None
    line_wave = context.nebular_templates_jax.line_wave_a
    traced = (line_wave, context.spec_wave_obs, cfg.observation.redshift, sigma_inst_ln)
    if any(isinstance(value, jax.core.Tracer) for value in traced):
        return None
    allowance = _gal_velocity_allowance_kms(cfg)
    if allowance is None or allowance >= 0.5 * C_KMS:
        return None
    wave = np.asarray(context.spec_wave_obs, dtype=float) / (1.0 + float(cfg.observation.redshift))
    wave = wave[np.isfinite(wave) & (wave > 0.0)]
    if wave.size == 0:
        return None
    sigma = np.sqrt(
        (float(cfg.nebular.lines_width) / (2.354820045 * C_KMS)) ** 2
        + (0.0 if sigma_inst_ln is None else float(np.max(sigma_inst_ln))) ** 2
    )
    reach = -np.log1p(-allowance / C_KMS) + _NEBULAR_LINE_REACH_SIGMA * max(sigma, 1.0e-6)
    ln_line = np.log(np.asarray(line_wave, dtype=float))
    keep = np.flatnonzero((ln_line > np.log(wave.min()) - reach) & (ln_line < np.log(wave.max()) + reach))
    return None if keep.size == ln_line.size else keep


def _spectral_nebular_emission_rest(context, spec_rest_wave, nebular, gal_v_kms):
    """Render the host nebular lines and continuum on the spectral pixels.

    The lines keep the integrated luminosities of the photometric nebular model,
    move with the stellar velocity, and have the nebular ``lines_width`` (FWHM)
    combined in quadrature with each pixel's instrumental resolution.

    Parameters
    ----------
    context : ModelContext
        Preloaded model context (data, templates, caches, and fit config).
    spec_rest_wave : jax.Array
        Rest-frame wavelength of each spectral pixel in Angstrom, shape (n_pix,).
    nebular : dict[str, Any]
        Output of ``_build_nebular_components``.
    gal_v_kms : float or jax.Array
        Stellar velocity offset in km/s, shared by the gas.

    Returns
    -------
    jax.Array
        Intrinsic (unattenuated) nebular L_lambda in W/Angstrom, shape (n_pix,).
    """
    sigma_inst_ln = _spectral_instrumental_sigma_ln(context)
    line_wave_rest = context.nebular_templates_jax.line_wave_a
    line_lumin = nebular["line_lumin"]
    keep = _nebular_lines_reaching_spectrum(context, sigma_inst_ln)
    # Shift before selecting so the velocity gradient sums over the same
    # line indices (including zeros) with and without coverage pruning.
    log_line_wave = jnp.log(line_wave_rest) + jnp.log1p(gal_v_kms / C_KMS)
    if keep is not None:
        log_line_wave = log_line_wave[keep]
        line_lumin = line_lumin[keep]
    sigma_ln = nebular["lines_width"] / (2.354820045 * C_KMS)
    if sigma_inst_ln is not None:
        sigma_ln = jnp.sqrt(sigma_ln**2 + jnp.asarray(sigma_inst_ln) ** 2)
    sigma_ln = jnp.maximum(jnp.broadcast_to(sigma_ln, spec_rest_wave.shape), 1.0e-6)[:, None]
    z = (jnp.log(spec_rest_wave)[:, None] - log_line_wave[None, :]) / sigma_ln
    profile = jnp.exp(-0.5 * z * z) / (sigma_ln * jnp.sqrt(2.0 * jnp.pi) * spec_rest_wave[:, None])
    lines = jnp.sum(line_lumin[None, :] * profile, axis=1)
    continuum = jnp.interp(spec_rest_wave, context.rest_wave_jax, nebular["continuum_rest"], left=0.0, right=0.0)
    return lines + continuum


def _broaden_spectral_host(context, spec_rest_wave, spec_host_intrinsic, gal_v_kms, gal_sigma_kms):
    """Apply stellar kinematics, instrument, and SSP template resolution to the spectral host.

    Each spectrum with a resolving power gets its own kernel from
    ``host_kernel_sigma_kms``; spectra without one keep the fitted dispersion as an
    effective broadening. ``gal_sigma_kms`` itself stays the intrinsic dispersion.
    """
    from ..spectral.model import host_kernel_sigma_kms

    lnwave = jnp.log(spec_rest_wave)
    sigma_inst_ln = _spectral_instrumental_sigma_ln(context)
    if sigma_inst_ln is None:
        return _shift_and_broaden_single_spectrum_lnlam(lnwave, spec_host_intrinsic, gal_v_kms, gal_sigma_kms)
    template_fwhm = context.fit_config.galaxy.ssp_template_fwhm_angstrom
    spectrum_index = np.asarray(context.spec_spectrum_index, dtype=int)
    padding = getattr(context, "spec_padding", None)
    if padding is not None and not isinstance(padding, jax.core.Tracer) and not np.any(padding):
        padding = None
    if padding is not None:
        # Zero the padding so the broadening sees the same zero edge as an unpadded spectrum.
        spec_host_intrinsic = jnp.where(padding, 0.0, spec_host_intrinsic)
    traced = isinstance(spec_rest_wave, jax.core.Tracer) or isinstance(sigma_inst_ln, jax.core.Tracer)
    broadened = jnp.zeros_like(spec_host_intrinsic)
    for index in np.unique(spectrum_index):
        pixels = spectrum_index == index
        first = int(np.flatnonzero(pixels)[0])
        if traced or padding is not None:
            real = jnp.asarray(pixels) if padding is None else jnp.asarray(pixels) & ~padding
            sigma_inst_kms = C_KMS * sigma_inst_ln[first]
            rest_wave_ref = jnp.nanmedian(jnp.where(real, spec_rest_wave, jnp.nan))
        else:
            sigma_inst_kms = C_KMS * float(sigma_inst_ln[first])
            rest_wave_ref = float(np.median(np.asarray(spec_rest_wave, dtype=float)[pixels]))
        kernel_sigma = host_kernel_sigma_kms(gal_sigma_kms, sigma_inst_kms, template_fwhm, rest_wave_ref)
        broadened = jnp.where(
            jnp.asarray(pixels),
            _shift_and_broaden_single_spectrum_lnlam(lnwave, spec_host_intrinsic, gal_v_kms, kernel_sigma),
            broadened,
        )
    return broadened


def _evaluate_spectral_components(
    wave_obs,
    redshift,
    continuum_mjy,
    cfg,
    line_prior_config,
    rest_wave,
    feii_template_flux,
    line_coverage_rest=None,
    fixed_narrow_fwhm_kms=None,
    fixed_narrow_amp_scale=None,
    feature_amplitude_scale=1.0,
    include_lines=True,
    instrumental_sigma_ln=None,
    bal_continuum_mjy=None,
    include_bal_components=True,
    line_mask_coverage_rest=None,
    instrument_index=None,
    pixel_padding=None,
    line_amp_groups=None,
    variability_factors=None,
):
    """Evaluate the built-in detailed spectral components.

    Parameters
    ----------
    wave_obs : jax.Array
        Observed-frame spectral pixel wavelengths in Angstrom, shape (n_pix,).
    redshift : float or jax.Array
        Source redshift.
    continuum_mjy : jax.Array
        Model continuum at the spectral pixels in mJy, shape (n_pix,).
    cfg : FitConfig
        Fit configuration (normally ``context.fit_config``).
    line_prior_config : dict[str, Any]
        Prior overrides for the spectral line/feature sites.
    rest_wave : jax.Array
        Native Fe II template rest-frame wavelengths in Angstrom.
    feii_template_flux : jax.Array
        Native Fe II template luminosity on ``rest_wave``.
    line_coverage_rest : tuple[float, float] or None
        Rest-frame wavelength range (Angstrom) covered by spectra, or None.
    fixed_narrow_fwhm_kms : float or None
        If set, fixed FWHM in km/s for all narrow lines.
    fixed_narrow_amp_scale : float or None
        If set, multiplicative scale applied to narrow-line amplitudes.
    feature_amplitude_scale : float or jax.Array
        Calibration scale defining the observed-spectrum coordinate system for
        sampled line, Fe II, and Balmer amplitudes.
    include_lines : bool
        Whether the broad and narrow emission lines are evaluated.
    instrumental_sigma_ln : jax.Array, optional
        Optional static per-pixel instrumental sigma in ln(wavelength).
    bal_continuum_mjy : jax.Array, optional
        Compact AGN disk continuum subject to BAL absorption.
    include_bal_components : bool, optional
        Whether BAL absorption custom components are active. Other custom
        continuum and line components are unaffected.
    line_mask_coverage_rest : tuple[float, float], optional
        Rest-frame (min, max) data coverage that masks lines of the table built
        from ``line_coverage_rest`` (see ``AGNConfig.line_activation_rest``).
    instrument_index, pixel_padding : array_like, optional
        Per-pixel spectrum index and padding flags, passed to
        :func:`jaxsedfit.spectral.api.evaluate_joint_spectral_components`.
    line_amp_groups : numpy.ndarray, optional
        Per-group (init, min, max) line amplitudes, shape (3, n_groups), replacing the
        line table's.
    variability_factors : dict, optional
        Per-pixel AGN variability factors on the broad lines, Fe II and Balmer
        continuum (keys ``line_broad``, ``feii``, ``balmer``).
    """
    try:
        from ..spectral.api import SpectralComponentConfig, evaluate_joint_spectral_components
        from ..spectral.custom_components import is_bal_absorption_component
    except Exception as exc:  # pragma: no cover - exercised only without optional dependency
        raise ImportError(
            "Unable to load the built-in detailed spectral backend."
        ) from exc

    spectral_cfg = cfg.agn

    def _active_components(components):
        components = tuple(components or ())
        if include_bal_components:
            return components
        return tuple(
            component
            for component in components
            if not is_bal_absorption_component(component)
        )

    component_cfg = SpectralComponentConfig(
        use_lines=bool(spectral_cfg.fit_lines and include_lines),
        tied_lines=bool(spectral_cfg.tied_lines),
        use_feii=bool(spectral_cfg.fit_feii),
        use_balmer_continuum=bool(spectral_cfg.fit_balmer_continuum),
        multiplicative_tilt=bool(spectral_cfg.fit_spectrum_tilt),
        line_table=spectral_cfg.line_table,
        line_prior_config=line_prior_config,
        line_flux_scale_mjy=float(spectral_cfg.line_flux_scale_mjy),
        line_coverage_rest=line_coverage_rest,
        line_mask_coverage_rest=line_mask_coverage_rest,
        line_amp_groups=line_amp_groups,
        include_elg_narrow_lines=bool(spectral_cfg.include_elg_narrow_lines),
        include_high_ionization_lines=bool(spectral_cfg.include_high_ionization_lines),
        broad_fwhm_kms_default=DEFAULT_BROAD_LINE_WIDTH_KMS,
        feii_fwhm_kms_default=DEFAULT_BROAD_LINE_WIDTH_KMS,
        feii_fwhm_kms_max=FEII_FWHM_KMS_MAX,
        feii_shift_max=FEII_SHIFT_MAX,
        feii_fnu_pivot_rest=4575.0,
        balmer_velocity_kms_default=DEFAULT_BALMER_VEL_KMS,
        balmer_velocity_kms_max=BALMER_VEL_KMS_MAX,
        broadening_convolution=spectral_cfg.broadening_convolution,
        fixed_narrow_fwhm_kms=fixed_narrow_fwhm_kms,
        fixed_narrow_amp_scale=fixed_narrow_amp_scale,
        custom_components=_active_components(spectral_cfg.custom_components),
        custom_line_components=_active_components(spectral_cfg.custom_line_components),
        components=_active_components(getattr(spectral_cfg, "components", ())),
    )
    result = evaluate_joint_spectral_components(
        wave_obs,
        redshift,
        continuum_mjy,
        config=component_cfg,
        feii_template_wave_rest=rest_wave,
        feii_template_flux=feii_template_flux,
        site_prefix="spectral",
        feature_amplitude_scale=feature_amplitude_scale,
        instrumental_sigma_ln=instrumental_sigma_ln,
        bal_continuum_mjy=bal_continuum_mjy,
        instrument_index=instrument_index,
        pixel_padding=pixel_padding,
        variability_factors=variability_factors,
    )
    result["component_config"] = component_cfg
    return result


def _smooth_feature_grid(wave_min, wave_max, n_grid):
    """Log-spaced grid over [wave_min, wave_max] with both end points exact.

    ``jnp.geomspace`` can round its end points inside the range, which would put the extreme
    filter samples outside the grid, where the interpolation fills zeros.
    """
    return jnp.geomspace(wave_min, wave_max, n_grid).at[0].set(wave_min).at[-1].set(wave_max)


def _project_spectral_smooth_state_filters(
    context,
    state,
    redshift,
    component_cfg,
    feii_template_wave,
    feii_template_flux,
    coverage_rest,
):
    """Project smooth spectral features through filters from one shared log grid.

    The fitted Fe II (optical-to-UV ratio, width, shift and BAL absorption
    included) is rendered once on this grid. The part inside the spectral
    coverage is returned as the in-spectrum Fe II and the part outside it as
    the extrapolated Fe II, so photometric bands beyond the spectrum see the
    same Fe II model as the spectrum, as the extrapolated lines do.

    Fe II broadening and Balmer-edge smoothing are the expensive operations.
    Rendering them independently on every packed filter curve creates a large
    batched FFT graph.  A single log-wavelength rendering is sufficiently fine
    for these broad components; its result is interpolated onto the native
    filter curves before exact filter quadrature.
    """
    from ..spectral.api import render_joint_feature_state

    curves = context.packed_filter_curves_jax
    valid_filter_waves = [
        np.asarray(filt.wave, dtype=float)
        for filt in context.filters
        if np.asarray(filt.wave).size > 0
    ]
    if not valid_filter_waves:
        empty = jnp.zeros_like(context.filter_effective_wavelength_jax)
        return empty, empty, empty
    wave_min = min(float(np.min(wave)) for wave in valid_filter_waves)
    wave_max = max(float(np.max(wave)) for wave in valid_filter_waves)
    n_grid = int(context.fit_config.agn.feature_grid_size)
    feature_wave = _smooth_feature_grid(wave_min, wave_max, n_grid)
    # Lines have their own analytic, flux-conserving filter projection. Avoid
    # constructing their many-component profiles in this smooth-feature pass.
    smooth_component_cfg = replace(component_cfg, use_lines=False)
    rendered = render_joint_feature_state(
        feature_wave,
        redshift,
        state,
        config=smooth_component_cfg,
        feii_template_wave_rest=feii_template_wave,
        feii_template_flux=feii_template_flux,
    )
    if coverage_rest is None and context.fit_config.observation.fits_redshift:
        spec_wave = jnp.asarray(context.spec_wave_obs, dtype=jnp.float64)
        spec_mask = jnp.asarray(context.spec_mask, dtype=bool)
        valid = spec_mask & jnp.isfinite(spec_wave) & (spec_wave > 0.0)
        spec_min = jnp.min(jnp.where(valid, spec_wave, jnp.inf))
        spec_max = jnp.max(jnp.where(valid, spec_wave, -jnp.inf))
        margin = max(
            float(context.fit_config.agn.line_coverage_margin_kms),
            0.0,
        ) / C_KMS
        coverage_min = spec_min * (1.0 - margin)
        coverage_max = spec_max * (1.0 + margin)
        transition = jnp.maximum(margin * 0.5 * (spec_min + spec_max) / 6.0, 1.0e-3)
        covered = jax.nn.sigmoid((feature_wave - coverage_min) / transition) * jax.nn.sigmoid(
            (coverage_max - feature_wave) / transition
        )
    elif coverage_rest is None:
        covered = jnp.ones_like(feature_wave)
    else:
        feature_wave_rest = feature_wave / jnp.maximum(1.0 + redshift, 1.0e-8)
        covered = (
            (feature_wave_rest >= coverage_rest[0])
            & (feature_wave_rest <= coverage_rest[1])
        ).astype(jnp.float64)
    feii_grid = covered * rendered["feii"]
    extrapolated_feii_grid = (1.0 - covered) * rendered["feii"]

    def _interpolate_one(wave):
        return (
            jnp.interp(wave, feature_wave, feii_grid, left=0.0, right=0.0),
            jnp.interp(wave, feature_wave, extrapolated_feii_grid, left=0.0, right=0.0),
            jnp.interp(wave, feature_wave, rendered["balmer"], left=0.0, right=0.0),
        )

    feii_fnu, extrapolated_feii_fnu, balmer_fnu = jax.vmap(_interpolate_one)(curves.wave)
    return (
        _project_fnu_mjy_filter_curves(context, curves.wave, feii_fnu),
        _project_fnu_mjy_filter_curves(context, curves.wave, extrapolated_feii_fnu),
        _project_fnu_mjy_filter_curves(context, curves.wave, balmer_fnu),
    )


def _project_fnu_mjy_filter_curves(context: ModelContext, wave_obs, fnu_mjy):
    """Project f-nu samples on packed native filter curves into band fluxes."""
    curves = context.packed_filter_curves_jax
    wave_obs = jnp.asarray(wave_obs, dtype=jnp.float64)
    fnu_mjy = jnp.asarray(fnu_mjy, dtype=jnp.float64)
    conversion = 1.0e-10 / 299792458.0 * 1.0e29
    flambda = fnu_mjy / jnp.maximum(conversion * wave_obs * wave_obs, 1.0e-30)
    weighted = jnp.where(curves.valid_mask, flambda * curves.transmission, 0.0)
    mean_flambda = jnp.trapezoid(weighted, wave_obs, axis=1) / jnp.maximum(curves.denom, 1.0e-30)
    return conversion * context.filter_effective_wavelength_jax**2 * mean_flambda


def _project_spectral_custom_state_filters(
    context,
    state,
    redshift,
    component_cfg,
    *,
    bal_continuum_mjy=None,
):
    """Render sampled custom components on native filter grids and integrate them."""
    from ..spectral.api import render_joint_feature_state

    curves = context.packed_filter_curves_jax
    rendered = render_joint_feature_state(
        curves.wave,
        redshift,
        state,
        config=replace(component_cfg, use_lines=False, use_feii=False, use_balmer_continuum=False),
        bal_continuum_mjy=bal_continuum_mjy,
    )
    custom = rendered["custom"]
    zero = jnp.zeros_like(curves.wave)
    continuum = rendered["custom_continuum"]
    broad = sum(
        (
            custom[component.output_name]
            for component in component_cfg.custom_line_components
            if component.line_kind == "broad"
        ),
        zero,
    )
    narrow = sum(
        (
            custom[component.output_name]
            for component in component_cfg.custom_line_components
            if component.line_kind == "narrow"
        ),
        zero,
    )
    return tuple(
        _project_fnu_mjy_filter_curves(context, curves.wave, value)
        for value in (continuum, broad, narrow)
    )


def _project_spectral_line_state_filters(
    context: ModelContext,
    state,
    redshift,
    broad_only=None,
    component_cfg=None,
    component_weight=None,
    return_per_line=False,
):
    """Project sampled log-wavelength Gaussians using flux-conserving local grids.

    ``component_weight`` (per component, optional) scales each Gaussian, e.g.
    the coverage weight of :func:`_consistent_line_coverage`.
    """
    amps = jnp.asarray(state.get("line_amp_per_component", jnp.zeros(0)), dtype=jnp.float64)
    n_filters = context.packed_filter_curves_jax.wave.shape[0]
    if not amps.size:
        total = jnp.zeros((n_filters,), dtype=jnp.float64)
        if return_per_line:
            return total, jnp.zeros((n_filters, 0), dtype=jnp.float64)
        return total
    if component_weight is not None:
        amps = amps * jnp.asarray(component_weight, dtype=jnp.float64)
    mus = jnp.asarray(state["line_mu_per_component"], dtype=jnp.float64)
    sigs = jnp.asarray(state["line_sig_per_component"], dtype=jnp.float64)
    broad_mask = jnp.asarray(state["line_broad_mask_per_component"], dtype=jnp.float64)
    if broad_only is True:
        amps = amps * broad_mask
    elif broad_only is False:
        amps = amps * (1.0 - broad_mask)
    nodes = jnp.linspace(-7.0, 7.0, 33, dtype=jnp.float64)
    rest_wave = jnp.exp(mus[:, None] + sigs[:, None] * nodes[None, :])
    obs_line_wave = rest_wave * (1.0 + redshift)
    fnu = amps[:, None] * jnp.exp(-0.5 * nodes[None, :] ** 2)
    if component_cfg is not None and broad_only is not False:
        from ..spectral.api import render_joint_feature_state

        bal_only_cfg = replace(
            component_cfg,
            use_lines=False,
            use_feii=False,
            use_balmer_continuum=False,
            custom_line_components=(),
        )
        bal_transmission = render_joint_feature_state(
            obs_line_wave,
            redshift,
            state,
            config=bal_only_cfg,
        )["bal_transmission"]
        if broad_only is True:
            fnu = fnu * bal_transmission
        else:
            fnu = fnu * (
                broad_mask[:, None] * bal_transmission
                + (1.0 - broad_mask[:, None])
            )
    conversion = 1.0e-10 / 299792458.0 * 1.0e29
    flambda = fnu / jnp.maximum(conversion * obs_line_wave**2, 1.0e-30)
    return _project_local_grid_filters(
        context, obs_line_wave, flambda, return_per_line=return_per_line
    )


# Relative wavelength tolerance for matching an SED template line to a fitted
# spectral line component (template and spectral tables use slightly different
# wavelengths and blend definitions, e.g. 1215 vs 1215.67 A, 1400 vs 1396.76/1402.06 A).
CONSISTENT_COVERAGE_MATCH_TOLERANCE = 0.005
# Tolerance in profile fraction below one half that still counts as covered.
COVERAGE_FRACTION_TOLERANCE = 1.0e-3
# Width of the smoothed coverage step in profile fraction, with a fitted redshift.
COVERAGE_FRACTION_SMOOTHING = 0.02


class LineCoverage(NamedTuple):
    """Per-component and per-template-line decisions of :func:`_consistent_line_coverage`.

    ``broad_template_outside`` and ``narrow_template_outside`` are the weights with
    which each template line's broad and narrow parts are extrapolated; the two can
    differ when a narrow core falls in a masked region that the broad wings span.
    """

    component_covered: Any
    broad_anchor_weight: Any
    narrow_anchor_weight: Any
    broad_template_outside: Any
    narrow_template_outside: Any
    broad_template_covered: Any
    narrow_template_covered: Any


def _inside_spectral_data(context: ModelContext, cfg: FitConfig, line_wave, redshift, family):
    """Weight in [0, 1] that a line at rest wavelength ``line_wave`` is covered by the data.

    A line is covered when at least half of its profile, a Gaussian at the
    nominal width of its family (``family`` 0: broad, 1: narrow; see
    ``preload.LINE_COVERAGE_FWHM_KMS``), falls on valid spectral pixels. At an
    edge of a spectrum this is the same as the centre lying inside the data; it
    also leaves out lines in masked regions and in gaps of the wavelength grid,
    while a broad line with a few masked pixels at its peak but well-sampled
    wings stays covered. The profile fraction is read from the per-object table
    ``context.spec_line_coverage_fraction``. With a fixed redshift the decision
    is a hard step; with a fitted redshift it is smoothed over profile fractions
    of about 0.45-0.55.
    """
    line_obs = jnp.asarray(line_wave, dtype=jnp.float64) * jnp.maximum(1.0 + redshift, 1.0e-8)
    grid = jnp.asarray(context.spec_line_coverage_grid, dtype=jnp.float64)
    table = jnp.asarray(context.spec_line_coverage_fraction, dtype=jnp.float64)[family]
    log_grid = grid[0] + grid[1] * jnp.arange(table.shape[0], dtype=jnp.float64)
    fraction = jnp.interp(jnp.log(jnp.maximum(line_obs, 1.0e-30)), log_grid, table, left=0.0, right=0.0)
    if not cfg.observation.fits_redshift:
        # A line centred exactly on an edge pixel (fraction 0.5) counts as covered;
        # the tolerance absorbs the table interpolation error.
        return (fraction >= 0.5 - COVERAGE_FRACTION_TOLERANCE).astype(jnp.float64)
    return jax.nn.sigmoid((fraction - 0.5) / COVERAGE_FRACTION_SMOOTHING)


def _nearest_template_match(nominal, line_wave):
    """One-hot (n_lines, n_components) match of each component to its nearest template line within tolerance."""
    rel = jnp.abs(nominal[None, :] / line_wave[:, None] - 1.0)
    nearest = jnp.argmin(rel, axis=0)
    within = jnp.min(rel, axis=0) < CONSISTENT_COVERAGE_MATCH_TOLERANCE
    one_hot = jnp.arange(line_wave.shape[0])[:, None] == nearest[None, :]
    return (one_hot & within[None, :]).astype(jnp.float64)


def _consistent_line_coverage(
    context: ModelContext,
    cfg: FitConfig,
    state,
    redshift,
    line_wave,
    line_blagn,
    line_narrow_template,
):
    """Decide fitted-or-extrapolated for every line with one rule: is it covered by the data?

    A line is covered when at least half of its profile, at the nominal broad
    or narrow width of its family, falls on valid spectral pixels (see
    :func:`_inside_spectral_data`). This is the centre rule at the edges of a
    spectrum, and it also handles masked regions and gaps inside the spectrum.

    * Each fitted component is matched to its nearest SED template line (0.5%
      tolerance). A matched component and its template line's part of the same
      family share one decision, taken at the template line's centre: covered
      -> the fitted component enters the photometry and that part of the
      template line is not extrapolated; not covered -> it is extrapolated and
      the component is left out. Unmatched components use their own nominal
      centre. Every transition is counted exactly once, also at the edges where
      the two tables' wavelengths differ slightly.
    * Template lines inside the data without a fitted counterpart are not
      extrapolated (the spectral model, which the spectrum constrains there,
      does not contain them).
    * The extrapolation anchors use only counted components matched to a
      template line with non-zero weight in the same family (broad / narrow),
      and the denominators sum exactly those template lines.

    ``agn.line_coverage_margin_kms`` is not used by this rule.
    """
    amps = jnp.asarray(state["line_amp_per_component"], dtype=jnp.float64)
    mus = jnp.asarray(state["line_mu_per_component"], dtype=jnp.float64)
    broad_mask = jnp.asarray(state["line_broad_mask_per_component"], dtype=jnp.float64)
    nominal = jnp.exp(jnp.asarray(state.get("line_ln_lambda0_per_component", mus), dtype=jnp.float64))
    line_wave = jnp.asarray(line_wave, dtype=jnp.float64)
    # Broad and narrow parts are judged with their own nominal widths.
    broad_inside = _inside_spectral_data(context, cfg, line_wave, redshift, 0)
    narrow_inside = _inside_spectral_data(context, cfg, line_wave, redshift, 1)
    match = _nearest_template_match(nominal, line_wave)
    matched = jnp.sum(match, axis=0)
    template_inside_for_component = broad_mask * jnp.sum(match * broad_inside[:, None], axis=0) + (
        1.0 - broad_mask
    ) * jnp.sum(match * narrow_inside[:, None], axis=0)
    own_inside = broad_mask * _inside_spectral_data(context, cfg, nominal, redshift, 0) + (
        1.0 - broad_mask
    ) * _inside_spectral_data(context, cfg, nominal, redshift, 1)
    component_covered = matched * template_inside_for_component + (1.0 - matched) * own_inside
    live = (amps != 0.0).astype(jnp.float64)
    broad_line = (jnp.asarray(line_blagn, dtype=jnp.float64) > 0.0).astype(jnp.float64)
    narrow_line = (jnp.asarray(line_narrow_template, dtype=jnp.float64) > 0.0).astype(jnp.float64)
    has_broad = jnp.max(match * (live * broad_mask)[None, :], axis=1)
    has_narrow = jnp.max(match * (live * (1.0 - broad_mask))[None, :], axis=1)
    broad_template_covered = broad_inside * has_broad * broad_line
    narrow_template_covered = narrow_inside * has_narrow * narrow_line
    broad_anchor_weight = live * broad_mask * jnp.sum(match * broad_template_covered[:, None], axis=0)
    narrow_anchor_weight = live * (1.0 - broad_mask) * jnp.sum(match * narrow_template_covered[:, None], axis=0)
    return LineCoverage(
        component_covered=component_covered,
        broad_anchor_weight=broad_anchor_weight,
        narrow_anchor_weight=narrow_anchor_weight,
        broad_template_outside=1.0 - broad_inside,
        narrow_template_outside=1.0 - narrow_inside,
        broad_template_covered=broad_template_covered,
        narrow_template_covered=narrow_template_covered,
    )


def _spectral_family_extrapolation(
    context: ModelContext,
    cfg: FitConfig,
    state,
    redshift,
    luminosity_distance_m,
    ebv_total,
    igm,
    line_wave,
    line_blagn,
    line_narrow_template,
    *,
    coverage: "LineCoverage | None" = None,
):
    """Anchor fixed-ratio out-of-coverage lines to fitted spectral family fluxes.

    ``coverage`` (from :func:`_consistent_line_coverage`, computed here when not
    given) decides which template lines are extrapolated; the broad and narrow
    anchors use only counted fitted components matched to template lines of the
    same family, and the denominators sum exactly those template lines.
    """
    amps = jnp.asarray(state.get("line_amp_per_component", jnp.zeros(0)), dtype=jnp.float64)
    if not amps.size:
        zeros = jnp.zeros_like(line_wave)
        return zeros, zeros, jnp.asarray(DEFAULT_BROAD_LINE_WIDTH_KMS), jnp.asarray(DEFAULT_NARROW_LINE_WIDTH_KMS)
    mus = jnp.asarray(state["line_mu_per_component"], dtype=jnp.float64)
    sigs = jnp.asarray(state["line_sig_per_component"], dtype=jnp.float64)
    broad_mask = jnp.asarray(state["line_broad_mask_per_component"], dtype=jnp.float64)
    component_wave = jnp.exp(mus)
    component_obs_wave = component_wave * (1.0 + redshift)
    conversion = 1.0e-10 / 299792458.0 * 1.0e29
    integrated_flux = amps * jnp.sqrt(2.0 * jnp.pi) * sigs / jnp.maximum(conversion * component_obs_wave, 1.0e-30)
    attenuation = 10 ** (_screen_magnitudes(ebv_total, component_wave) / -2.5)
    intrinsic_lumin = integrated_flux * 4.0 * jnp.pi * luminosity_distance_m**2 / jnp.maximum(attenuation, 1.0e-12)
    if coverage is None:
        coverage = _consistent_line_coverage(
            context, cfg, state, redshift, line_wave, line_blagn, line_narrow_template
        )
    broad_template_anchor = jnp.sum(line_blagn * coverage.broad_template_covered)
    narrow_template_anchor = jnp.sum(line_narrow_template * coverage.narrow_template_covered)
    broad_numerator = jnp.sum(intrinsic_lumin * coverage.broad_anchor_weight)
    narrow_numerator = jnp.sum(intrinsic_lumin * coverage.narrow_anchor_weight)
    # Widths from the same matched components.
    broad_mask = coverage.broad_anchor_weight
    intrinsic_lumin = intrinsic_lumin * (coverage.broad_anchor_weight + coverage.narrow_anchor_weight)
    narrow_family = coverage.narrow_anchor_weight
    broad_norm = jnp.where(
        broad_template_anchor > 0.0,
        broad_numerator / jnp.maximum(broad_template_anchor, 1.0e-30),
        0.0,
    )
    narrow_norm = jnp.where(
        narrow_template_anchor > 0.0,
        narrow_numerator / jnp.maximum(narrow_template_anchor, 1.0e-30),
        0.0,
    )
    broad_lumin = broad_norm * line_blagn * coverage.broad_template_outside
    narrow_lumin = narrow_norm * line_narrow_template * coverage.narrow_template_outside
    positive = jnp.clip(intrinsic_lumin, 0.0, None)
    broad_weight = positive * broad_mask
    narrow_weight = positive * narrow_family
    component_fwhm = 299792.458 * 2.354820045 * sigs
    broad_width = jnp.exp(jnp.sum(broad_weight * jnp.log(jnp.maximum(component_fwhm, 1.0))) / jnp.maximum(jnp.sum(broad_weight), 1.0e-30))
    narrow_width = jnp.exp(jnp.sum(narrow_weight * jnp.log(jnp.maximum(component_fwhm, 1.0))) / jnp.maximum(jnp.sum(narrow_weight), 1.0e-30))
    broad_width = jnp.where(jnp.sum(broad_weight) > 0.0, broad_width, DEFAULT_BROAD_LINE_WIDTH_KMS)
    narrow_width = jnp.where(jnp.sum(narrow_weight) > 0.0, narrow_width, DEFAULT_NARROW_LINE_WIDTH_KMS)
    return broad_lumin, narrow_lumin, broad_width, narrow_width
