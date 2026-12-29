"""The NumPyro SED model: evaluate_photometric_state and its public entry points."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist

from ..context.build import ModelContext
from ..spectral.reparameterization import TruncatedLogNormal
from ..spectral.results import SpectralSites
from .agn import (
    _balmer_continuum_jax,
    _native_balmer_series,
    _default_log_agn_amp_prior,
    _feii_component,
    _powerlaw_jax,
    _shift_and_broaden_single_spectrum_lnlam,
    _torus_component,
)
from .agn_variability import (
    _agn_variability_nev,
    _agn_variability_responsivities,
    _broad_line_responsivity,
    _sample_spectrum_agn_variability,
)
from .aperture import _apply_extended_capture, _host_capture_fraction
from .broad_lines import BROAD_LINE_GROUPS, _group_broad_line_fluxes, _spectral_broad_group_fluxes
from .constants import (
    AGN_BOLOMETRIC_CORRECTION_5100,
    BALMER_VEL_KMS_MAX,
    DEFAULT_BALMER_CONTINUUM_STRENGTH,
    DEFAULT_BALMER_VEL_KMS,
    DEFAULT_BROAD_LINE_WIDTH_KMS,
    DEFAULT_BROAD_LINE_WIDTH_KMS_MAX,
    DEFAULT_BROAD_LINE_WIDTH_KMS_MIN,
    DEFAULT_NARROW_LINE_WIDTH_KMS,
    DEFAULT_NARROW_LINE_WIDTH_KMS_MAX,
    DEFAULT_NARROW_LINE_WIDTH_KMS_MIN,
    DEFAULT_NARROW_LINES_STRENGTH,
    FEII_FWHM_KMS_MAX,
    FEII_SHIFT_MAX,
    FEII_UV_OPTICAL_SPLIT_A,
    GRAHSP_BIATTENUATION_BREAK_A,
    GRAHSP_EBV_MAX,
    GRAHSP_EBV_MIN,
    GRAHSP_PL_BEND_LOC_A,
    GRAHSP_PL_BEND_LOC_HIGH_A,
    GRAHSP_PL_BEND_LOC_LOW_A,
    GRAHSP_PL_BEND_WIDTH,
    GRAHSP_PL_BEND_WIDTH_HIGH,
    GRAHSP_PL_BEND_WIDTH_LOW,
    GRAHSP_PL_CUTOFF_A,
    GRAHSP_PL_SLOPE_HIGH,
    GRAHSP_PL_SLOPE_LOW,
    GRAHSP_SI_ABS_LAM_A,
    GRAHSP_SI_ABS_WIDTH_A,
    GRAHSP_SI_EM_LAM_A,
    GRAHSP_SI_EM_WIDTH_A,
    NOLL_DELTA_MAX,
    NOLL_DELTA_MIN,
    NOLL_DELTA_PRIOR_LOC,
    NOLL_DELTA_PRIOR_SCALE,
)
from .cosmology import _luminosity_distance_m_jax
from .dust import (
    DustScreen,
    _absorbed_line_luminosity,
    _apply_biattenuation,
    _attenuation_curve,
    _band_transmitted_fraction,
    _host_dl07_emission,
    _host_dust_emission,
    _noll2009_bump_strength,
    _screen_magnitudes,
)
from .joint_spectrum import (
    _broaden_spectral_host,
    _consistent_line_coverage,
    _evaluate_spectral_components,
    _fixed_spectral_line_coverage_rest,
    _flambda_to_mjy,
    _photometric_agn_line_mask,
    _project_spectral_custom_state_filters,
    _project_spectral_line_state_filters,
    _project_spectral_smooth_state_filters,
    _spectral_family_extrapolation,
    _spectral_instrumental_sigma_ln,
    _spectral_line_mask_coverage_rest,
    _spectral_nebular_emission_rest,
    _spectrum_continuum_log_pivot,
)
from .likelihood import (
    _sample_spectral_jitter_variance,
    photometric_loglike,
    spectroscopic_loglike,
)
from .line_profiles import _line_gaussians
from .metallicity import _fixed_metallicity_host_basis, _resolve_tied_metallicity
from .nebular import _build_nebular_components
from .photometry import (
    _can_use_fixed_filter_projection,
    _can_use_redshift_filter_projection,
    _igm_transmission_at_redshift,
    _local_integrated_line_obs_sed,
    _project_filters,
    _project_fixed_cached_local_line_filters,
    _project_fixed_cached_local_nebular_line_filters,
    _project_integrated_local_line_filters,
    _project_local_line_filters,
    _project_redshift_luminosity_filters,
    _project_rest_luminosity_filters,
    _redshift_to_obs,
)
from .priors import (
    _prior_distribution,
    _sample_bounded_normal,
    _sample_log_positive_from_distribution,
    _sample_positive,
    _sample_positive_distribution,
    _sample_prior,
    _sample_redshift,
)
from .stellar import (
    _build_host_state,
    _contract_ssp_basis,
    _empty_host_state,
    _host_rest_on_basis,
    _young_host_rest_on_basis,
)
from .utils import _bool_to_jnp, _np_to_jnp, _safe_log10


def evaluate_photometric_state(
    context: ModelContext,
    include_components: bool = False,
    include_sed_agn_features: bool = True,
    include_spectral_features: bool = True,
    add_likelihood: bool = True,
    return_state: bool = True,
    force_component_fluxes: bool = False,
    include_spectral_lines: bool = True,
    include_spectral_bal: bool = True,
):
    """Evaluate one jaxsedfit photometric model state inside a NumPyro trace.

    Parameters
    ----------
    context : ModelContext
        Preloaded model context (data, templates, caches, and fit config).
    include_components : bool
        If True, compute per-component observed SEDs and band fluxes for diagnostics.
    include_sed_agn_features : bool
        Whether the native SED AGN features (emission lines, Fe II, Balmer continuum)
        are included.
    include_spectral_features : bool
        Whether detailed spectral-engine features (Fe II, Balmer continuum, custom
        components) are evaluated.
    include_spectral_lines : bool
        Whether detailed broad and narrow emission lines are active. Smooth
        spectral features such as Fe II and Balmer continuum remain controlled
        by ``include_spectral_features``.
    include_spectral_bal : bool
        Whether BAL absorption custom components are active. Ordinary custom
        components remain controlled by ``include_spectral_features``.
    add_likelihood : bool
        If True, add the photometric and spectroscopic log-likelihood factors to the
        trace.
    return_state : bool
        If True, return the dictionary of model products; otherwise return None.
    force_component_fluxes : bool
        Compute component band fluxes even when the likelihood does not need them.
    """
    # Unpack the static context: grids, templates, data and the enabled components.
    cfg = context.fit_config
    prior_config = cfg.prior_config.to_mapping()
    rest_wave = context.rest_wave_jax
    obs_wave = context.obs_wave_jax
    feii_template_on_rest = context.feii_template_on_rest_jax
    feii_template_wave_native = _np_to_jnp(context.templates.feii_wave)
    feii_template_flux_native = _np_to_jnp(context.templates.feii_lumin)
    line_wave = _np_to_jnp(context.templates.line_wave)
    line_blagn = _np_to_jnp(context.templates.line_blagn)
    line_sy2 = _np_to_jnp(context.templates.line_sy2)
    line_liner = _np_to_jnp(context.templates.line_liner)
    filter_wavelength = context.filter_effective_wavelength_jax
    obs_fluxes = _np_to_jnp(context.fluxes)
    obs_errors = _np_to_jnp(context.errors)
    upper_limits = _bool_to_jnp(context.upper_limits)
    data_mask = _bool_to_jnp(context.data_mask)
    spec_wave_obs = _np_to_jnp(context.spec_wave_obs)
    spec_fluxes = _np_to_jnp(context.spec_fluxes)
    spec_errors = _np_to_jnp(context.spec_errors)
    spec_mask = _bool_to_jnp(context.spec_mask)
    spec_spectrum_index = jnp.asarray(context.spec_spectrum_index, dtype=jnp.int32)
    spec_spatial_scale_arcsec = _np_to_jnp(context.spec_effective_spatial_scale_arcsec)
    dust_alpha_grid = np.asarray(context.templates.dust_alpha_grid, dtype=float)
    fit_host = bool(cfg.galaxy.fit_host)
    fit_agn = bool(cfg.agn.fit_agn)
    spatial_scale_arcsec = _np_to_jnp(context.effective_spatial_scale_arcsec)
    photometry_total_capture = _bool_to_jnp(context.photometry_total_capture)
    spectroscopy_enabled = bool(
        cfg.spectroscopy is not None
        and bool(cfg.spectroscopy_list)
        and context.spec_has_data
    )
    spectral_cfg = cfg.agn
    spectral_engine_enabled = spectroscopy_enabled
    configured_spectral_lines = bool(
        spectral_engine_enabled
        and spectral_cfg.fit_lines
    )
    shared_spectral_lines = bool(
        spectral_engine_enabled
        and spectral_cfg.fit_lines
    )
    active_spectral_lines = bool(
        configured_spectral_lines
        and include_spectral_features
        and include_spectral_lines
    )
    use_native_feii = bool(
        include_sed_agn_features
        and not (spectral_engine_enabled and bool(spectral_cfg.fit_feii))
    )
    use_native_balmer = bool(
        include_sed_agn_features
        and not (spectral_engine_enabled and bool(spectral_cfg.fit_balmer_continuum))
    )
    spectral_line_activation_rest = _fixed_spectral_line_coverage_rest(context, cfg) if spectroscopy_enabled else None
    spectral_line_mask_coverage_rest = (
        _spectral_line_mask_coverage_rest(context, cfg) if spectroscopy_enabled else None
    )
    # Coverage of the data itself: equals the line-table range unless the table is fixed.
    spectral_line_coverage_rest = (
        spectral_line_activation_rest
        if spectral_line_mask_coverage_rest is None
        else spectral_line_mask_coverage_rest
    )
    has_phot_spatial_scale = bool(
        np.any(np.isfinite(context.effective_spatial_scale_arcsec) & (np.asarray(context.effective_spatial_scale_arcsec, dtype=float) > 0.0))
    )
    missing_partial_photometry_scale = (
        ~np.asarray(context.photometry_total_capture, dtype=bool)
        & ~(
            np.isfinite(context.effective_spatial_scale_arcsec)
            & (np.asarray(context.effective_spatial_scale_arcsec, dtype=float) > 0.0)
        )
    )
    has_missing_partial_photometry_scale = bool(np.any(missing_partial_photometry_scale))
    has_spec_spatial_scale = bool(
        spectroscopy_enabled
        and np.any(np.isfinite(context.spec_effective_spatial_scale_arcsec) & (np.asarray(context.spec_effective_spatial_scale_arcsec, dtype=float) > 0.0))
    )
    host_capture_enabled = bool(
        fit_host
        and cfg.likelihood.use_host_capture_model
        and (
            has_phot_spatial_scale
            or has_spec_spatial_scale
            or has_missing_partial_photometry_scale
        )
    )
    skip_coarse_agn_line_grid = bool(
        fit_agn
        and include_sed_agn_features
        and cfg.likelihood.use_local_line_photometry
        and not include_components
        and not spectroscopy_enabled
        and not cfg.likelihood.attenuation_model_uncertainty
    )
    skip_coarse_nebular_line_grid = bool(
        fit_host
        and cfg.nebular.enabled
        and cfg.nebular.emission
        and cfg.likelihood.use_local_line_photometry
        and not include_components
        and not spectroscopy_enabled
        and not cfg.likelihood.attenuation_model_uncertainty
    )
    # Redshift and luminosity distance.
    if cfg.observation.fits_redshift:
        redshift = _sample_redshift(context, prior_config, cfg)
        luminosity_distance_m = _luminosity_distance_m_jax(
            redshift,
            cfg.galaxy.cosmology_h0,
            cfg.galaxy.cosmology_om0,
        )
        igm = _igm_transmission_at_redshift(context, redshift)
    else:
        redshift = context.fixed_redshift_jax
        luminosity_distance_m = context.fixed_luminosity_distance_m_jax
        igm = context.fixed_igm_jax
    # Host galaxy: stellar populations from the SFH, plus the stellar kinematics when a
    # spectrum is fitted.
    needs_spec_host_basis = bool(
        spectroscopy_enabled
        and context.spec_host_basis_jax is not None
        and context.spec_rest_wave_jax.size == context.spec_wave_obs.size
        and not cfg.observation.fits_redshift
    )
    shared_zgas, shared_gal_lgmet = _resolve_tied_metallicity(context, prior_config)
    host_state = (
        _build_host_state(
            context,
            prior_config,
            full_output=include_components or needs_spec_host_basis,
            shared_gal_lgmet=shared_gal_lgmet,
            redshift=redshift,
        )
        if fit_host
        else _empty_host_state(context)
    )
    host_rest = host_state["host_rest"]
    host_kinematics_enabled = bool(fit_host and cfg.galaxy.fit_host_kinematics and spectroscopy_enabled)
    if host_kinematics_enabled:
        gal_v_kms = _sample_prior(prior_config, "gal_v_kms", dist.Normal(0.0, 150.0))
        gal_sigma_kms = _sample_prior(prior_config, "gal_sigma_kms", dist.HalfNormal(150.0))
        # Fixed-redshift joint fits have a dense spectroscopic host basis below.
        # Apply LOS kinematics there only: the global SED grid is intentionally
        # coarse over several wavelength decades and cannot resolve a
        # ~100-km/s convolution without severe Fourier ringing.
        if not needs_spec_host_basis:
            host_rest = _shift_and_broaden_single_spectrum_lnlam(
                jnp.log(rest_wave),
                host_rest,
                gal_v_kms,
                gal_sigma_kms,
            )
    else:
        gal_v_kms = jnp.asarray(0.0, dtype=jnp.float64)
        gal_sigma_kms = jnp.asarray(0.0, dtype=jnp.float64)

    host_llambda_5100 = jnp.interp(5100.0, rest_wave, host_rest, left=0.0, right=0.0) if fit_host else jnp.asarray(0.0, dtype=jnp.float64)
    # AGN normalization (the disk luminosity at 5100 A).
    if fit_agn:
        # Infer the AGN normalization directly from the photometry rather than
        # forcing the host 5100 A continuum to set the AGN amplitude.
        fracagn_5100 = jnp.asarray(0.999, dtype=jnp.float64)
        log_agn_amp = _sample_prior(
            prior_config,
            "log_agn_amp",
            _default_log_agn_amp_prior(context, cfg.observation.redshift),
        )
        agn_amp = jnp.exp(log_agn_amp)
        if fit_host:
            agn_llambda_5100 = agn_amp / 5100.0
            fracagn_5100 = jnp.clip(
                agn_llambda_5100 / jnp.maximum(agn_llambda_5100 + jnp.clip(host_llambda_5100, 0.0, 1.0e60), 1.0e-30),
                1.0e-4,
                0.999,
            )
    else:
        fracagn_5100 = jnp.asarray(1.0e-4, dtype=jnp.float64)
        agn_amp = jnp.asarray(0.0, dtype=jnp.float64)
        log_agn_amp = jnp.log(jnp.clip(agn_amp, 1.0e-30, 1.0e80))

    agn_type = int(cfg.agn.agn_type)
    if fit_agn:
        # Accretion disk: GRAHSP bent power law.
        pl_slope = _sample_prior(
            prior_config,
            "pl_slope",
            dist.TruncatedNormal(-1.85, 0.6, low=GRAHSP_PL_SLOPE_LOW, high=GRAHSP_PL_SLOPE_HIGH),
        )
        # GRAHSP fixes the short-wavelength slope to zero. Keeping this
        # deterministic by default also removes a weakly identified UV-shape
        # degree of freedom from broadband-only fits: with the default bend
        # width it also reshapes the optical/NIR continuum. Supply a
        # ``uv_slope`` prior to fit it, e.g. TruncatedNormal(-0.6, 0.4,
        # low=-1.5, high=0.3) for the EUV composite alpha_nu ~= -1.4.
        if prior_config.get("uv_slope") is not None:
            uv_slope = _sample_prior(prior_config, "uv_slope", dist.Normal(0.0, 1.0))
        else:
            uv_slope = jnp.asarray(0.0, dtype=jnp.float64)
            numpyro.deterministic("uv_slope", uv_slope)
        pl_bend_loc = _sample_positive_distribution(
            prior_config,
            value_key="pl_bend_loc",
            log_key="log_pl_bend_loc",
            default_value_distribution=dist.TruncatedNormal(
                GRAHSP_PL_BEND_LOC_A,
                500.0,
                low=GRAHSP_PL_BEND_LOC_LOW_A,
                high=GRAHSP_PL_BEND_LOC_HIGH_A,
            ),
            default_log_distribution=dist.Normal(np.log(GRAHSP_PL_BEND_LOC_A), 0.2),
        )
        pl_bend_width = _sample_positive_distribution(
            prior_config,
            value_key="pl_bend_width",
            log_key="log_pl_bend_width",
            default_value_distribution=dist.TruncatedNormal(
                5.05,
                4.95,
                low=GRAHSP_PL_BEND_WIDTH_LOW,
                high=GRAHSP_PL_BEND_WIDTH_HIGH,
            ),
            default_log_distribution=dist.Normal(np.log(GRAHSP_PL_BEND_WIDTH), 0.4),
        )
        pl_cutoff = jnp.asarray(GRAHSP_PL_CUTOFF_A, dtype=jnp.float64)
        numpyro.deterministic("pl_cutoff", pl_cutoff)
        disk_rest = _powerlaw_jax(rest_wave, agn_amp / 5100.0, uv_slope, pl_slope, 5100.0, pl_bend_loc, pl_bend_width, pl_cutoff)

        # Torus: GRAHSP cool and hot dust components.
        fcov = _sample_positive_distribution(
            prior_config,
            value_key="fcov",
            log_key="log_fcov",
            default_value_distribution=dist.Uniform(0.05, 0.95),
            default_log_distribution=dist.Uniform(np.log(0.05), np.log(0.95)),
        )
        si = _sample_prior(prior_config, "si", dist.Normal(0.0, 1.0))
        cool_lam = _sample_positive_distribution(
            prior_config,
            value_key="cool_lam",
            log_key="log_cool_lam",
            default_value_distribution=dist.Uniform(10.0, 30.0),
            default_log_distribution=dist.TransformedDistribution(
                dist.Uniform(10.0, 30.0),
                dist.transforms.ExpTransform().inv,
            ),
        )
        cool_width = _sample_positive_distribution(
            prior_config,
            value_key="cool_width",
            log_key="log_cool_width",
            default_value_distribution=dist.Uniform(0.2, 0.65),
            default_log_distribution=dist.TransformedDistribution(
                dist.Uniform(0.2, 0.65),
                dist.transforms.ExpTransform().inv,
            ),
        )
        hot_lam = _sample_positive_distribution(
            prior_config,
            value_key="hot_lam",
            log_key="log_hot_lam",
            default_value_distribution=dist.Uniform(1.0, 5.5),
            default_log_distribution=dist.TransformedDistribution(
                dist.Uniform(1.0, 5.5),
                dist.transforms.ExpTransform().inv,
            ),
        )
        hot_width = _sample_positive_distribution(
            prior_config,
            value_key="hot_width",
            log_key="log_hot_width",
            default_value_distribution=dist.Uniform(0.2, 0.65),
            default_log_distribution=dist.TransformedDistribution(
                dist.Uniform(0.2, 0.65),
                dist.transforms.ExpTransform().inv,
            ),
        )
        hot_fcov = _sample_positive_distribution(
            prior_config,
            value_key="hot_fcov",
            log_key="log_hot_fcov",
            default_value_distribution=dist.LogUniform(0.04, 10.0),
            default_log_distribution=dist.Uniform(np.log(0.04), np.log(10.0)),
            default_to_log=True,
        )
        torus_rest = _torus_component(
            rest_wave,
            fcov,
            si,
            cool_lam,
            cool_width,
            hot_lam,
            hot_width,
            hot_fcov,
            0.29,
            GRAHSP_SI_EM_LAM_A,
            GRAHSP_SI_ABS_LAM_A,
            GRAHSP_SI_EM_WIDTH_A,
            GRAHSP_SI_ABS_WIDTH_A,
            agn_amp,
        )

        # AGN emission lines on the SED grid, then Fe II and the Balmer continuum.
        if include_sed_agn_features:
            if shared_spectral_lines or (
                configured_spectral_lines and not active_spectral_lines
            ):
                broad_lines_strength = jnp.asarray(1.0, dtype=jnp.float64)
                narrow_lines_strength = jnp.asarray(DEFAULT_NARROW_LINES_STRENGTH, dtype=jnp.float64)
                broad_line_width = jnp.asarray(DEFAULT_BROAD_LINE_WIDTH_KMS, dtype=jnp.float64)
                narrow_line_width = jnp.asarray(DEFAULT_NARROW_LINE_WIDTH_KMS, dtype=jnp.float64)
            else:
                broad_lines_strength = _sample_positive_distribution(
                    prior_config,
                    value_key="broad_lines_strength",
                    log_key="log_broad_lines_strength",
                    default_value_distribution=dist.LogUniform(0.3, 20.0),
                    default_log_distribution=dist.Uniform(np.log(0.3), np.log(20.0)),
                )
                narrow_lines_strength = _sample_positive_distribution(
                    prior_config,
                    value_key="narrow_lines_strength",
                    log_key="log_narrow_lines_strength",
                    default_value_distribution=dist.LogNormal(np.log(DEFAULT_NARROW_LINES_STRENGTH), 0.5),
                    default_log_distribution=dist.Normal(np.log(DEFAULT_NARROW_LINES_STRENGTH), 0.5),
                )
                broad_line_width = _sample_log_positive_from_distribution(
                    prior_config,
                    value_key="broad_line_width_kms",
                    log_key="log_broad_line_width_kms",
                    default_distribution=dist.TruncatedNormal(
                        np.log(DEFAULT_BROAD_LINE_WIDTH_KMS),
                        0.4,
                        low=np.log(DEFAULT_BROAD_LINE_WIDTH_KMS_MIN),
                        high=np.log(DEFAULT_BROAD_LINE_WIDTH_KMS_MAX),
                    ),
                )
                narrow_line_width = _sample_log_positive_from_distribution(
                    prior_config,
                    value_key="narrow_line_width_kms",
                    log_key="log_narrow_line_width_kms",
                    default_distribution=dist.TruncatedNormal(
                        np.log(DEFAULT_NARROW_LINE_WIDTH_KMS),
                        0.3,
                        low=np.log(DEFAULT_NARROW_LINE_WIDTH_KMS_MIN),
                        high=np.log(DEFAULT_NARROW_LINE_WIDTH_KMS_MAX),
                    ),
                )
            balmer_enabled = bool(use_native_balmer and cfg.agn.fit_balmer_continuum and agn_type == 1)
            if balmer_enabled:
                balmer_norm = _sample_positive_distribution(
                    prior_config,
                    value_key="balmer_norm",
                    log_key="log_balmer_norm",
                    default_value_distribution=dist.LogNormal(np.log(DEFAULT_BALMER_CONTINUUM_STRENGTH), 1.0),
                    default_log_distribution=dist.Normal(np.log(DEFAULT_BALMER_CONTINUUM_STRENGTH), 1.0),
                )
                balmer_tau = _sample_positive_distribution(
                    prior_config,
                    value_key="balmer_tau",
                    log_key="log_balmer_tau",
                    default_value_distribution=dist.LogNormal(np.log(1.0), 0.5),
                    default_log_distribution=dist.Normal(np.log(1.0), 0.5),
                )
                balmer_vel = _sample_positive_distribution(
                    prior_config,
                    value_key="balmer_vel",
                    log_key="log_balmer_vel",
                    default_value_distribution=TruncatedLogNormal(
                        np.log(DEFAULT_BALMER_VEL_KMS), 0.4, BALMER_VEL_KMS_MAX
                    ),
                    default_log_distribution=dist.TruncatedNormal(
                        np.log(DEFAULT_BALMER_VEL_KMS), 0.4, high=np.log(BALMER_VEL_KMS_MAX)
                    ),
                )
            else:
                balmer_norm = jnp.asarray(0.0, dtype=jnp.float64)
                balmer_tau = jnp.asarray(1.0, dtype=jnp.float64)
                balmer_vel = jnp.asarray(DEFAULT_BALMER_VEL_KMS, dtype=jnp.float64)
        else:
            broad_lines_strength = jnp.asarray(0.0, dtype=jnp.float64)
            narrow_lines_strength = jnp.asarray(0.0, dtype=jnp.float64)
            broad_line_width = jnp.asarray(DEFAULT_BROAD_LINE_WIDTH_KMS, dtype=jnp.float64)
            narrow_line_width = jnp.asarray(DEFAULT_NARROW_LINE_WIDTH_KMS, dtype=jnp.float64)
            balmer_norm = jnp.asarray(0.0, dtype=jnp.float64)
            balmer_tau = jnp.asarray(1.0, dtype=jnp.float64)
            balmer_vel = jnp.asarray(DEFAULT_BALMER_VEL_KMS, dtype=jnp.float64)
            balmer_enabled = False
        l_agn_lambda_5100 = agn_amp / 5100.0
        agn_bol_luminosity = agn_amp * AGN_BOLOMETRIC_CORRECTION_5100
        l_broadlines = 0.02 * l_agn_lambda_5100 * broad_lines_strength
        l_narrowlines = 0.002 * l_agn_lambda_5100 * narrow_lines_strength

        suppress_joint_stage_lines = bool(
            configured_spectral_lines and not active_spectral_lines
        )
        if skip_coarse_agn_line_grid or suppress_joint_stage_lines:
            line_bl_rest = jnp.zeros_like(rest_wave)
            line_nl_rest = jnp.zeros_like(rest_wave)
            line_liner_rest = jnp.zeros_like(rest_wave)
            line_rest = jnp.zeros_like(rest_wave)
        else:
            line_bl_rest = jnp.where(
                agn_type == 1,
                _line_gaussians(rest_wave, line_wave, l_broadlines * line_blagn, broad_line_width),
                jnp.zeros_like(rest_wave),
            )
            line_nl_rest = jnp.where(
                agn_type in (1, 2),
                _line_gaussians(rest_wave, line_wave, l_narrowlines * line_sy2, narrow_line_width),
                jnp.zeros_like(rest_wave),
            )
            line_liner_rest = jnp.where(
                agn_type == 3,
                _line_gaussians(rest_wave, line_wave, l_narrowlines * line_liner, narrow_line_width),
                jnp.zeros_like(rest_wave),
            )
            line_rest = line_bl_rest + line_nl_rest + line_liner_rest

        if use_native_feii and agn_type == 1:
            feii_norm = _sample_positive_distribution(
                prior_config,
                value_key="feii_norm",
                log_key="log_feii_norm",
                default_value_distribution=dist.LogUniform(0.63, 31.6),
                default_log_distribution=dist.Uniform(np.log(0.63), np.log(31.6)),
            )
            l_feii = feii_norm * l_broadlines
            # Free optical-to-UV Fe II ratio. The template fixes that ratio, but
            # optical Fe II strength varies much more between quasars than UV
            # Fe II. The optical piece (redward of FEII_UV_OPTICAL_SPLIT_A) is
            # scaled by exp(log_feii_op_over_uv) before broadening, so width
            # and shift stay shared.
            log_feii_op_over_uv = _sample_prior(prior_config, "log_feii_op_over_uv", dist.Normal(0.0, 1.0))
            feii_template_on_rest = feii_template_on_rest * jnp.where(
                rest_wave >= FEII_UV_OPTICAL_SPLIT_A, jnp.exp(log_feii_op_over_uv), 1.0
            )
            if cfg.agn.fit_feii_broadening:
                feii_fwhm = _sample_positive_distribution(
                    prior_config,
                    value_key="feii_fwhm",
                    log_key="log_feii_fwhm",
                    default_value_distribution=TruncatedLogNormal(
                        np.log(DEFAULT_BROAD_LINE_WIDTH_KMS), 0.3, FEII_FWHM_KMS_MAX
                    ),
                    default_log_distribution=dist.TruncatedNormal(
                        np.log(DEFAULT_BROAD_LINE_WIDTH_KMS), 0.3, high=np.log(FEII_FWHM_KMS_MAX)
                    ),
                )
                feii_shift = _sample_prior(
                    prior_config, "feii_shift", dist.TruncatedNormal(0.0, 0.01, low=-FEII_SHIFT_MAX, high=FEII_SHIFT_MAX)
                )
                feii_rest = _feii_component(rest_wave, feii_template_on_rest, l_feii, feii_fwhm, feii_shift)
            else:
                feii_fwhm = jnp.asarray(DEFAULT_BROAD_LINE_WIDTH_KMS, dtype=jnp.float64)
                feii_shift = jnp.asarray(0.0, dtype=jnp.float64)
                feii_rest = l_feii * jnp.maximum(feii_template_on_rest, 0.0)
        else:
            feii_norm = jnp.asarray(0.0, dtype=jnp.float64)
            feii_fwhm = jnp.asarray(DEFAULT_BROAD_LINE_WIDTH_KMS, dtype=jnp.float64)
            feii_shift = jnp.asarray(0.0, dtype=jnp.float64)
            feii_rest = jnp.zeros_like(rest_wave)
        balmer_rest = (
            _balmer_continuum_jax(
                rest_wave,
                l_agn_lambda_5100 * balmer_norm,
                15000.0,
                balmer_tau,
                balmer_vel,
            )
            + _native_balmer_series(
                rest_wave,
                context.templates.line_wave,
                context.templates.line_blagn,
                l_broadlines * line_blagn,
                broad_line_width,
                l_agn_lambda_5100 * balmer_norm,
                balmer_vel,
            )
            if balmer_enabled
            else jnp.zeros_like(rest_wave)
        )
    else:
        uv_slope = jnp.asarray(0.0, dtype=jnp.float64)
        pl_slope = jnp.asarray(-1.0, dtype=jnp.float64)
        pl_bend_loc = jnp.asarray(GRAHSP_PL_BEND_LOC_A, dtype=jnp.float64)
        pl_bend_width = jnp.asarray(GRAHSP_PL_BEND_WIDTH, dtype=jnp.float64)
        pl_cutoff = jnp.asarray(GRAHSP_PL_CUTOFF_A, dtype=jnp.float64)
        disk_rest = jnp.zeros_like(rest_wave)
        fcov = jnp.asarray(0.0, dtype=jnp.float64)
        si = jnp.asarray(0.0, dtype=jnp.float64)
        cool_lam = jnp.asarray(17.0, dtype=jnp.float64)
        cool_width = jnp.asarray(0.45, dtype=jnp.float64)
        hot_lam = jnp.asarray(2.0, dtype=jnp.float64)
        hot_width = jnp.asarray(0.5, dtype=jnp.float64)
        hot_fcov = jnp.asarray(0.0, dtype=jnp.float64)
        torus_rest = jnp.zeros_like(rest_wave)
        broad_lines_strength = jnp.asarray(0.0, dtype=jnp.float64)
        narrow_lines_strength = jnp.asarray(0.0, dtype=jnp.float64)
        broad_line_width = jnp.asarray(DEFAULT_BROAD_LINE_WIDTH_KMS, dtype=jnp.float64)
        narrow_line_width = jnp.asarray(DEFAULT_NARROW_LINE_WIDTH_KMS, dtype=jnp.float64)
        balmer_norm = jnp.asarray(0.0, dtype=jnp.float64)
        balmer_tau = jnp.asarray(1.0, dtype=jnp.float64)
        balmer_vel = jnp.asarray(DEFAULT_BALMER_VEL_KMS, dtype=jnp.float64)
        l_agn_lambda_5100 = jnp.asarray(0.0, dtype=jnp.float64)
        agn_bol_luminosity = jnp.asarray(0.0, dtype=jnp.float64)
        line_bl_rest = jnp.zeros_like(rest_wave)
        line_nl_rest = jnp.zeros_like(rest_wave)
        line_liner_rest = jnp.zeros_like(rest_wave)
        line_rest = jnp.zeros_like(rest_wave)
        feii_norm = jnp.asarray(0.0, dtype=jnp.float64)
        feii_fwhm = jnp.asarray(DEFAULT_BROAD_LINE_WIDTH_KMS, dtype=jnp.float64)
        feii_shift = jnp.asarray(0.0, dtype=jnp.float64)
        feii_rest = jnp.zeros_like(rest_wave)
        balmer_rest = jnp.zeros_like(rest_wave)

    # Dust: host and nuclear attenuation screens, and host dust emission.
    from .dustlaw import ExtendedLogEBV

    dust_prior = ExtendedLogEBV()
    ebv_gal = (
        _sample_positive_distribution(
            prior_config,
            value_key="ebv_gal",
            log_key="log_ebv_gal",
            default_value_distribution=dist.TransformedDistribution(
                dist.Uniform(np.log(GRAHSP_EBV_MIN), np.log(GRAHSP_EBV_MAX)),
                dist.transforms.ExpTransform(),
            ),
            default_log_distribution=dust_prior,
            default_to_log=True,
        )
        if fit_host
        else jnp.asarray(0.0, dtype=jnp.float64)
    )
    ebv_agn = (
        _sample_positive_distribution(
            prior_config,
            value_key="ebv_agn",
            log_key="log_ebv_agn",
            default_value_distribution=dist.TransformedDistribution(
                dist.Uniform(np.log(GRAHSP_EBV_MIN), np.log(GRAHSP_EBV_MAX)),
                dist.transforms.ExpTransform(),
            ),
            default_log_distribution=dust_prior,
            default_to_log=True,
        )
        if fit_agn
        else jnp.asarray(0.0, dtype=jnp.float64)
    )
    noll_delta = None
    if fit_host and cfg.galaxy.attenuation_curve == "noll2009":
        noll_delta = _sample_bounded_normal(
            prior_config, "dust_delta", NOLL_DELTA_PRIOR_LOC, NOLL_DELTA_PRIOR_SCALE, NOLL_DELTA_MIN, NOLL_DELTA_MAX
        )
        numpyro.deterministic("dust_bump_strength", _noll2009_bump_strength(noll_delta))
    # Screens handed to the line projectors: a bare E(B-V) on the default single
    # curve, or the host (Noll) plus AGN (GRAHSP) screens.
    if noll_delta is None:
        host_screen = ebv_gal
        agn_screen = ebv_gal + ebv_agn
    else:
        host_screen = DustScreen(ebv_gal, 0.0, noll_delta)
        agn_screen = DustScreen(ebv_gal, ebv_agn, noll_delta)
    if cfg.galaxy.use_energy_balance and fit_host and cfg.galaxy.dust_model == "dale2014":
        dust_alpha_low = max(0.75, float(np.min(dust_alpha_grid)))
        dust_alpha_high = min(2.75, float(np.max(dust_alpha_grid)))
        if "dust_alpha" in prior_config:
            dust_alpha = _sample_bounded_normal(
                prior_config,
                "dust_alpha",
                cfg.galaxy.dust_alpha,
                0.4,
                float(np.min(dust_alpha_grid)),
                float(np.max(dust_alpha_grid)),
            )
        else:
            # Continuous equivalent of the GRAHSP/CIGALE galdale grid, which
            # assigns equal prior weight over alpha=0.75--2.75.
            dust_alpha = numpyro.sample(
                "dust_alpha",
                dist.Uniform(dust_alpha_low, dust_alpha_high),
            )
    else:
        dust_alpha = jnp.asarray(float(cfg.galaxy.dust_alpha), dtype=jnp.float64)
    if cfg.galaxy.use_energy_balance and fit_host and cfg.galaxy.dust_model == "dl07":
        if "dust_umin" in prior_config:
            dust_umin = _sample_bounded_normal(
                prior_config,
                "dust_umin",
                cfg.galaxy.dust_umin,
                2.0,
                0.1,
                25.0,
            )
        else:
            # Prospector's one-dimensional DL07 shape prior.
            dust_umin = numpyro.sample("dust_umin", dist.Uniform(0.1, 25.0))
    else:
        dust_umin = jnp.asarray(float(cfg.galaxy.dust_umin), dtype=jnp.float64)
    # Photometric model-error terms.
    if cfg.likelihood.fit_systematics_width:
        if "systematics_width" in prior_config or "log_systematics_width" in prior_config:
            systematics_width = _sample_positive(
                prior_config,
                value_key="systematics_width",
                log_key="log_systematics_width",
                default_value=float(cfg.likelihood.systematics_width_prior_scale),
                default_log_scale=1.0,
                default_family="exponential",
            )
        else:
            systematics_width = _sample_log_positive_from_distribution(
                prior_config,
                value_key="systematics_width",
                log_key="log_systematics_width",
                default_distribution=dist.TruncatedNormal(
                    np.log(0.10),
                    0.05,
                    low=np.log(0.07),
                    high=np.log(0.15),
                ),
            )
    else:
        systematics_width = jnp.asarray(float(cfg.likelihood.systematics_width), dtype=jnp.float64)
    if cfg.likelihood.fit_agn_systematics_width and fit_agn:
        agn_systematics_width = _sample_positive(
            prior_config,
            value_key="agn_systematics_width",
            log_key="log_agn_systematics_width",
            default_value=float(cfg.likelihood.agn_systematics_width_prior_scale),
            default_log_scale=0.5,
            default_family="lognormal",
        )
    else:
        agn_systematics_width = jnp.asarray(float(cfg.likelihood.agn_systematics_width), dtype=jnp.float64)
    # Nebular emission, then the attenuation of host and AGN light.
    nebular = _build_nebular_components(
        context,
        host_state,
        host_rest,
        prior_config,
        build_line_sed=not skip_coarse_nebular_line_grid,
        shared_zgas=shared_zgas,
    )
    # Birth clouds: the young stars and the nebular emission see an extra screen on top of ebv_gal,
    # applied here so that every later product (photometry, spectra, energy balance) includes it.
    birth_cloud_screen = None
    birth_cloud_dust_luminosity = jnp.asarray(0.0, dtype=jnp.float64)
    if fit_host and cfg.galaxy.differential_attenuation:
        delta_ebv = ebv_gal * (1.0 / float(cfg.galaxy.old_to_young_ebv_ratio) - 1.0)
        birth_cloud_screen = DustScreen(delta_ebv, 0.0, noll_delta) if noll_delta is not None else delta_ebv
        bc_rest = 10 ** (_screen_magnitudes(birth_cloud_screen, rest_wave) / -2.5)
        bc_lines = 10 ** (_screen_magnitudes(birth_cloud_screen, context.nebular_templates_jax.line_wave_a) / -2.5)
        young_rest = _young_host_rest_on_basis(context, host_state, context.host_basis_jax)
        birth_cloud_dust_luminosity = (
            jnp.trapezoid((young_rest + nebular["continuum_rest"]) * (1.0 - bc_rest), rest_wave)
            + jnp.sum(nebular["line_lumin"] * (1.0 - bc_lines))
        )
        host_rest = host_rest - young_rest * (1.0 - bc_rest)
        nebular = {
            **nebular,
            "lines_rest": nebular["lines_rest"] * bc_rest,
            "continuum_rest": nebular["continuum_rest"] * bc_rest,
            "emission_rest": nebular["emission_rest"] * bc_rest,
            "line_lumin": nebular["line_lumin"] * bc_lines,
        }
        numpyro.deterministic("ebv_gal_young_fit", ebv_gal + delta_ebv)
    host_with_nebular_rest = host_rest + nebular["absorption_rest"] + nebular["emission_rest"]
    agn_attenuated_input_rest = disk_rest + feii_rest + line_rest + balmer_rest
    gal_att_rest, agn_attenuated_rest, host_absorbed_rest, dust_luminosity = _apply_biattenuation(
        rest_wave,
        host_with_nebular_rest,
        agn_attenuated_input_rest,
        ebv_gal,
        ebv_agn,
        -1.2,
        -3.0,
        1.2,
        GRAHSP_BIATTENUATION_BREAK_A,
        noll_delta=noll_delta,
    )
    if skip_coarse_nebular_line_grid:
        # Narrow lines are generally unresolved by the broadband rest-wave
        # grid.  Use their conserved integrated luminosities for energy
        # balance instead of integrating undersampled Gaussian profiles.
        dust_luminosity = dust_luminosity + _absorbed_line_luminosity(
            context.nebular_templates_jax.line_wave_a,
            nebular["line_lumin"],
            ebv_gal,
            -1.2,
            -3.0,
            1.2,
            GRAHSP_BIATTENUATION_BREAK_A,
            noll_delta=noll_delta,
        )
    dust_luminosity = dust_luminosity + nebular["dust_luminosity"] + birth_cloud_dust_luminosity
    attenuation_curve = _attenuation_curve(rest_wave, -1.2, -3.0, 1.2, GRAHSP_BIATTENUATION_BREAK_A)
    gal_att_factor = 10 ** (_screen_magnitudes(host_screen, rest_wave, attenuation_curve) / -2.5)
    agn_att_factor = 10 ** (_screen_magnitudes(agn_screen, rest_wave, attenuation_curve) / -2.5)
    host_stellar_att_rest = (host_rest + nebular["absorption_rest"]) * gal_att_factor
    nebular_att_rest = nebular["emission_rest"] * gal_att_factor
    nebular_lines_att_rest = nebular["lines_rest"] * gal_att_factor
    nebular_continuum_att_rest = nebular["continuum_rest"] * gal_att_factor
    disk_att_rest = disk_rest * agn_att_factor
    # The compact torus is seen through the same foreground host screen as
    # the rest of the source. Its own nuclear obscuration is already encoded
    # by the torus template, so do not apply the additional AGN E(B-V).
    torus_att_rest = torus_rest * gal_att_factor
    feii_att_rest = feii_rest * agn_att_factor
    line_bl_att_rest = line_bl_rest * agn_att_factor
    line_nl_att_rest = line_nl_rest * agn_att_factor
    line_liner_att_rest = line_liner_rest * agn_att_factor
    line_att_rest = line_rest * agn_att_factor
    balmer_att_rest = balmer_rest * agn_att_factor
    if cfg.galaxy.use_energy_balance and fit_host:
        if cfg.galaxy.dust_model == "dl07":
            dust_rest = _host_dl07_emission(context, dust_luminosity, dust_umin)
        else:
            dust_rest = _host_dust_emission(context, dust_luminosity, dust_alpha)
    else:
        dust_rest = jnp.zeros_like(rest_wave)
    agn_rest = agn_attenuated_rest + torus_att_rest
    total_rest = gal_att_rest + dust_rest + agn_rest
    direct_intrinsic_rest = host_with_nebular_rest + agn_attenuated_input_rest
    direct_attenuated_rest = gal_att_rest + agn_attenuated_rest
    # Project the rest-frame SED through the filters.
    fast_projection_enabled = _can_use_fixed_filter_projection(context, cfg)
    redshift_projection_enabled = (
        _can_use_redshift_filter_projection(context, cfg)
        and not include_components
        and not spectroscopy_enabled
    )
    needs_obs_sed = bool(include_components or spectroscopy_enabled)

    def band_fluxes(rest_lumin):
        """Return band fluxes in mJy of a rest-frame luminosity density on ``rest_wave``."""
        if fast_projection_enabled:
            return _project_rest_luminosity_filters(context, rest_lumin)
        if redshift_projection_enabled:
            return _project_redshift_luminosity_filters(context, rest_lumin, redshift)
        obs = _redshift_to_obs(rest_wave, rest_lumin * igm, obs_wave, redshift, luminosity_distance_m)
        return _project_filters(obs, context.packed_filters_jax)

    if fast_projection_enabled:
        total_obs = _redshift_to_obs(rest_wave, total_rest * igm, obs_wave, redshift, luminosity_distance_m) if needs_obs_sed else jnp.zeros_like(obs_wave)
        pred_fluxes_raw = _project_rest_luminosity_filters(context, total_rest)
    elif redshift_projection_enabled:
        total_obs = jnp.zeros_like(obs_wave)
        pred_fluxes_raw = _project_redshift_luminosity_filters(context, total_rest, redshift)
    else:
        total_obs = _redshift_to_obs(rest_wave, total_rest * igm, obs_wave, redshift, luminosity_distance_m)
        pred_fluxes_raw = _project_filters(total_obs, context.packed_filters_jax)
    # Replace the coarse-grid emission-line photometry with lines integrated on local
    # fine grids.
    local_agn_line_fluxes = jnp.zeros_like(pred_fluxes_raw)
    local_broad_line_fluxes = jnp.zeros_like(pred_fluxes_raw)
    local_narrow_line_fluxes = jnp.zeros_like(pred_fluxes_raw)
    coarse_agn_line_fluxes = jnp.zeros_like(pred_fluxes_raw)
    correct_agn_line_photometry = (
        fit_agn
        and include_sed_agn_features
        and not (configured_spectral_lines and not active_spectral_lines)
        and bool(cfg.likelihood.use_local_line_photometry)
    )
    if correct_agn_line_photometry:
        photometric_agn_line_mask = _photometric_agn_line_mask(context, cfg, line_wave, redshift)
        if agn_type == 1:
            local_broad_line_lumin = l_broadlines * line_blagn
            local_narrow_line_lumin = l_narrowlines * line_sy2
        elif agn_type == 2:
            local_broad_line_lumin = jnp.zeros_like(line_wave)
            local_narrow_line_lumin = l_narrowlines * line_sy2
        elif agn_type == 3:
            local_broad_line_lumin = jnp.zeros_like(line_wave)
            local_narrow_line_lumin = l_narrowlines * line_liner
        else:
            local_broad_line_lumin = jnp.zeros_like(line_wave)
            local_narrow_line_lumin = jnp.zeros_like(line_wave)
        local_broad_line_lumin = local_broad_line_lumin * photometric_agn_line_mask
        local_narrow_line_lumin = local_narrow_line_lumin * photometric_agn_line_mask
        if context.fixed_local_line_projection_cache_jax is not None and not cfg.observation.fits_redshift:
            local_broad_line_fluxes = _project_fixed_cached_local_line_filters(
                context,
                local_broad_line_lumin,
                broad_line_width,
                agn_screen,
            )
            local_narrow_line_fluxes = _project_fixed_cached_local_line_filters(
                context,
                local_narrow_line_lumin,
                narrow_line_width,
                agn_screen,
            )
        else:
            local_broad_line_fluxes = _project_local_line_filters(
                context,
                line_wave,
                local_broad_line_lumin,
                broad_line_width,
                agn_screen,
                redshift,
                luminosity_distance_m,
                igm,
            )
            local_narrow_line_fluxes = _project_local_line_filters(
                context,
                line_wave,
                local_narrow_line_lumin,
                narrow_line_width,
                agn_screen,
                redshift,
                luminosity_distance_m,
                igm,
            )
        local_agn_line_fluxes = local_broad_line_fluxes + local_narrow_line_fluxes
        coarse_agn_line_fluxes = band_fluxes(line_att_rest)
        pred_fluxes_raw = pred_fluxes_raw - coarse_agn_line_fluxes + local_agn_line_fluxes
    local_nebular_line_fluxes = jnp.zeros_like(pred_fluxes_raw)
    coarse_nebular_line_fluxes = jnp.zeros_like(pred_fluxes_raw)
    correct_nebular_line_photometry = (
        fit_host
        and bool(cfg.nebular.enabled)
        and bool(cfg.nebular.emission)
        and bool(cfg.likelihood.use_local_line_photometry)
    )
    if correct_nebular_line_photometry:
        if context.fixed_local_nebular_line_projection_cache_jax is not None and not cfg.observation.fits_redshift:
            local_nebular_line_fluxes = _project_fixed_cached_local_nebular_line_filters(
                context,
                nebular["line_lumin"],
                nebular["lines_width"],
                host_screen,
            )
        else:
            local_nebular_line_fluxes = _project_integrated_local_line_filters(
                context,
                context.nebular_templates_jax.line_wave_a,
                nebular["line_lumin"],
                nebular["lines_width"],
                host_screen,
                redshift,
                luminosity_distance_m,
                igm,
            )
        coarse_nebular_line_fluxes = band_fluxes(nebular_lines_att_rest)
        pred_fluxes_raw = pred_fluxes_raw - coarse_nebular_line_fluxes + local_nebular_line_fluxes
    host_dust_fluxes_total = jnp.zeros_like(pred_fluxes_raw)
    # Host aperture capture: each photometric aperture sees only part of the extended host.
    if host_capture_enabled or include_components or spectroscopy_enabled:
        host_obs = (
            jnp.zeros_like(obs_wave)
            if redshift_projection_enabled and not (include_components or spectroscopy_enabled)
            else _redshift_to_obs(rest_wave, gal_att_rest * igm, obs_wave, redshift, luminosity_distance_m)
        )
        if fast_projection_enabled:
            host_fluxes_total = _project_rest_luminosity_filters(context, gal_att_rest)
        elif redshift_projection_enabled:
            host_fluxes_total = _project_redshift_luminosity_filters(context, gal_att_rest, redshift)
        else:
            host_fluxes_total = _project_filters(host_obs, context.packed_filters_jax)
        if correct_nebular_line_photometry:
            host_fluxes_total = host_fluxes_total - coarse_nebular_line_fluxes + local_nebular_line_fluxes
        if host_capture_enabled:
            host_dust_fluxes_total = band_fluxes(dust_rest)
    else:
        host_obs = jnp.zeros_like(total_obs)
        host_fluxes_total = jnp.zeros_like(pred_fluxes_raw)
    if host_capture_enabled:
        log_host_capture_scale_arcsec = _sample_prior(
            prior_config,
            "log_host_capture_scale_arcsec",
            dist.Normal(np.log(3.0), 1.0),
        )
        host_capture_slope = jnp.asarray(2.0, dtype=jnp.float64)
        phot_capture_raw = _host_capture_fraction(
            spatial_scale_arcsec,
            jnp.exp(log_host_capture_scale_arcsec),
        )
        phot_scale_valid = jnp.isfinite(spatial_scale_arcsec) & (spatial_scale_arcsec > 0.0)
        if has_missing_partial_photometry_scale:
            missing_indices = np.flatnonzero(missing_partial_photometry_scale)
            missing_psf_capture_values = numpyro.sample(
                "missing_psf_host_capture_fraction",
                dist.Uniform(0.0, 1.0)
                .expand((len(missing_indices),))
                .to_event(1),
            )
            missing_psf_capture = jnp.ones_like(phot_capture_raw).at[
                jnp.asarray(missing_indices, dtype=jnp.int32)
            ].set(missing_psf_capture_values)
        else:
            missing_psf_capture = jnp.ones_like(phot_capture_raw)
        host_capture_fraction = jnp.where(
            photometry_total_capture,
            1.0,
            jnp.where(phot_scale_valid, phot_capture_raw, missing_psf_capture),
        )
        # Per-spectrum host capture, tabulated at preload in ln host scale (the
        # aperture blurred by the seeing when both are known).
        from ..context.spectral_data import SPEC_CAPTURE_LOG_R_GRID

        spec_capture_table = jnp.asarray(context.spec_host_capture_table, dtype=jnp.float64)
        spec_capture_raw = jax.vmap(
            lambda row: jnp.interp(log_host_capture_scale_arcsec, jnp.asarray(SPEC_CAPTURE_LOG_R_GRID), row)
        )(spec_capture_table) if spec_capture_table.shape[0] else jnp.ones_like(spec_spatial_scale_arcsec)
        spec_scale_valid = jnp.isfinite(spec_spatial_scale_arcsec) & (spec_spatial_scale_arcsec > 0.0)
        spec_host_capture_fraction_by_spectrum = jnp.where(spec_scale_valid, spec_capture_raw, 1.0)
    else:
        log_host_capture_scale_arcsec = jnp.asarray(np.log(3.0), dtype=jnp.float64)
        host_capture_slope = jnp.asarray(2.0, dtype=jnp.float64)
        host_capture_fraction = jnp.ones_like(pred_fluxes_raw)
        spec_host_capture_fraction_by_spectrum = jnp.ones_like(spec_spatial_scale_arcsec)
    host_capture_source_fluxes = host_fluxes_total + host_dust_fluxes_total
    agn_narrow_line_fluxes_total = jnp.zeros_like(pred_fluxes_raw)
    if host_capture_enabled and fit_agn and include_sed_agn_features:
        if correct_agn_line_photometry:
            agn_narrow_line_fluxes_total = local_narrow_line_fluxes
        else:
            agn_narrow_line_fluxes_total = band_fluxes(line_nl_att_rest)
    extended_capture_source_fluxes = host_capture_source_fluxes + agn_narrow_line_fluxes_total
    host_fluxes = host_fluxes_total * host_capture_fraction
    captured_host_dust_fluxes = host_dust_fluxes_total * host_capture_fraction
    captured_agn_narrow_line_fluxes = agn_narrow_line_fluxes_total * host_capture_fraction
    captured_extended_source_fluxes = extended_capture_source_fluxes * host_capture_fraction
    pred_fluxes = (
        pred_fluxes_raw
        if not host_capture_enabled
        else _apply_extended_capture(pred_fluxes_raw, extended_capture_source_fluxes, host_capture_fraction)
    )

    # Spectrum model. These defaults are kept when no spectrum is fitted.
    spec_model_fluxes = jnp.zeros_like(spec_fluxes)
    spec_host_model_fluxes = jnp.zeros_like(spec_fluxes)
    spec_disk_model_fluxes = jnp.zeros_like(spec_fluxes)
    spec_torus_model_fluxes = jnp.zeros_like(spec_fluxes)
    spec_continuum_model_fluxes = jnp.zeros_like(spec_fluxes)
    spectrum_scale = jnp.asarray(1.0, dtype=jnp.float64)
    log_spectrum_scale = jnp.asarray(0.0, dtype=jnp.float64)
    agn_variability_index = None
    agn_responsivity = None
    spec_feature_variability_factors = None
    feature_amplitude_scale = jnp.asarray(1.0, dtype=jnp.float64)
    spec_chi2 = jnp.asarray(jnp.nan, dtype=jnp.float64)
    spec_n_eff = jnp.asarray(0.0, dtype=jnp.float64)
    spec_reduced_chi2 = jnp.asarray(jnp.nan, dtype=jnp.float64)
    spectral_line_photometry = jnp.zeros_like(pred_fluxes)
    spectral_feii_photometry = jnp.zeros_like(pred_fluxes)
    spectral_extrapolated_feii_photometry = jnp.zeros_like(pred_fluxes)
    spectral_balmer_photometry = jnp.zeros_like(pred_fluxes)
    spectral_extrapolated_broad_photometry = jnp.zeros_like(pred_fluxes)
    spectral_broad_photometry = jnp.zeros_like(pred_fluxes)
    need_broad_groups = include_components or force_component_fluxes
    if need_broad_groups:
        spectral_broad_group_photometry = jnp.zeros(
            (pred_fluxes.shape[0], len(BROAD_LINE_GROUPS)), dtype=pred_fluxes.dtype
        )
    spectral_custom_broad_photometry = jnp.zeros_like(pred_fluxes)
    spectral_extrapolated_narrow_photometry = jnp.zeros_like(pred_fluxes)
    spectral_extrapolated_broad_lumin = jnp.zeros_like(line_wave)
    spectral_extrapolated_narrow_lumin = jnp.zeros_like(line_wave)
    spectral_extrapolated_broad_width = jnp.asarray(DEFAULT_BROAD_LINE_WIDTH_KMS, dtype=jnp.float64)
    spectral_extrapolated_narrow_width = jnp.asarray(DEFAULT_NARROW_LINE_WIDTH_KMS, dtype=jnp.float64)
    spectral_photometry_adjustment = jnp.zeros_like(pred_fluxes)
    spectral_custom_continuum_photometry = jnp.zeros_like(pred_fluxes)
    spectral_line_obs_sed = jnp.zeros_like(obs_wave)
    spectral_feii_obs_sed = jnp.zeros_like(obs_wave)
    spectral_balmer_obs_sed = jnp.zeros_like(obs_wave)
    spectral_custom_continuum_obs_sed = jnp.zeros_like(obs_wave)
    spectral_bal_decrement_obs_sed = jnp.zeros_like(obs_wave)
    active_bal_component_config = None
    disk_obs_for_bal = (
        _redshift_to_obs(
            rest_wave,
            disk_att_rest * igm,
            obs_wave,
            redshift,
            luminosity_distance_m,
        )
        if spectroscopy_enabled and include_spectral_features
        else jnp.zeros_like(obs_wave)
    )
    if spectroscopy_enabled:
        # Continuum (host, disk and torus) on the spectral pixels.
        use_spec_resolution_continuum = bool(
            context.spec_host_basis_jax is not None
            and context.spec_rest_wave_jax.size == context.spec_wave_obs.size
            and not cfg.observation.fits_redshift
        )
        if use_spec_resolution_continuum:
            spec_rest_wave = context.spec_rest_wave_jax
            spec_igm = jnp.interp(spec_rest_wave, rest_wave, igm, left=0.0, right=0.0)
            spec_att_curve = _attenuation_curve(
                spec_rest_wave,
                -1.2,
                -3.0,
                1.2,
                GRAHSP_BIATTENUATION_BREAK_A,
            )
            spec_gal_att_factor = 10 ** (_screen_magnitudes(host_screen, spec_rest_wave, spec_att_curve) / -2.5)
            spec_agn_att_factor = 10 ** (_screen_magnitudes(agn_screen, spec_rest_wave, spec_att_curve) / -2.5)
            spec_nebular_absorption_rest = jnp.interp(
                spec_rest_wave,
                rest_wave,
                nebular["absorption_rest"],
                left=0.0,
                right=0.0,
            )
            # With metallicity and MDF width fixed, the pixel basis is summed over metallicity
            # once at trace time (as on the SED grid); only the age weights vary per call.
            spec_fixed_basis = (
                _fixed_metallicity_host_basis(context, prior_config, context.spec_host_basis_jax)
                if "host_ssp_weights" in host_state
                else None
            )
            if spec_fixed_basis is None:
                spec_host_intrinsic = _host_rest_on_basis(host_state, context.spec_host_basis_jax)
            else:
                spec_host_intrinsic = host_state["formed_mass"] * _contract_ssp_basis(
                    jnp.sum(host_state["host_ssp_weights"], axis=0),
                    spec_fixed_basis,
                    (0, 0),
                    getattr(context.spec_host_basis_jax, "rest_llambda_scale", 1.0),
                )
            if birth_cloud_screen is not None:
                spec_host_intrinsic = spec_host_intrinsic - _young_host_rest_on_basis(
                    context, host_state, context.spec_host_basis_jax
                ) * (1.0 - 10 ** (_screen_magnitudes(birth_cloud_screen, spec_rest_wave) / -2.5))
            if host_kinematics_enabled:
                spec_host_intrinsic = _broaden_spectral_host(
                    context, spec_rest_wave, spec_host_intrinsic, gal_v_kms, gal_sigma_kms
                )
            spec_host_rest = (spec_host_intrinsic + spec_nebular_absorption_rest) * spec_gal_att_factor
            if cfg.photometry is not None and fit_host and cfg.nebular.enabled:
                # Host nebular emission, tied to the SFR as on the photometry. Without it, the AGN
                # narrow lines absorb the host's star-forming lines (spectrum-only fits keep the
                # old behavior for now).
                spec_host_rest = spec_host_rest + spec_gal_att_factor * _spectral_nebular_emission_rest(
                    context, spec_rest_wave, nebular, gal_v_kms
                )
            spec_disk_rest = (
                _powerlaw_jax(
                    spec_rest_wave,
                    agn_amp / 5100.0,
                    uv_slope,
                    pl_slope,
                    5100.0,
                    pl_bend_loc,
                    pl_bend_width,
                    pl_cutoff,
                )
                * spec_agn_att_factor
            )
            spec_torus_rest = _torus_component(
                spec_rest_wave,
                fcov,
                si,
                cool_lam,
                cool_width,
                hot_lam,
                hot_width,
                hot_fcov,
                0.29,
                GRAHSP_SI_EM_LAM_A,
                GRAHSP_SI_ABS_LAM_A,
                GRAHSP_SI_EM_WIDTH_A,
                GRAHSP_SI_ABS_WIDTH_A,
                agn_amp,
            )
            # As on the SED grid (torus_att_rest), the torus sits behind the host screen.
            spec_torus_rest = spec_torus_rest * spec_gal_att_factor
            spec_denom = (
                4.0
                * jnp.pi
                * jnp.maximum(luminosity_distance_m, 1e-12) ** 2
                * jnp.maximum(1.0 + redshift, 1e-8)
            )
            spec_host_lambda = spec_host_rest * spec_igm / spec_denom
            spec_disk_lambda = spec_disk_rest * spec_igm / spec_denom
            spec_torus_lambda = spec_torus_rest * spec_igm / spec_denom
            if host_capture_enabled:
                spec_capture_at_pixel = spec_host_capture_fraction_by_spectrum[spec_spectrum_index]
                spec_host_lambda = spec_capture_at_pixel * spec_host_lambda
            spec_host_model_fluxes = _flambda_to_mjy(spec_wave_obs, spec_host_lambda)
            spec_disk_model_fluxes = _flambda_to_mjy(spec_wave_obs, spec_disk_lambda)
            spec_torus_model_fluxes = _flambda_to_mjy(spec_wave_obs, spec_torus_lambda)
            spec_model_fluxes = spec_host_model_fluxes + spec_disk_model_fluxes + spec_torus_model_fluxes
        else:
            disk_obs_for_spectrum = _redshift_to_obs(
                rest_wave,
                disk_att_rest * igm,
                obs_wave,
                redshift,
                luminosity_distance_m,
            )
            torus_obs_for_spectrum = _redshift_to_obs(
                rest_wave,
                torus_att_rest * igm,
                obs_wave,
                redshift,
                luminosity_distance_m,
            )
            spec_source_obs = host_obs + disk_obs_for_spectrum + torus_obs_for_spectrum
            spec_model_lambda = jnp.interp(spec_wave_obs, obs_wave, spec_source_obs, left=0.0, right=0.0)
            spec_host_lambda = jnp.interp(spec_wave_obs, obs_wave, host_obs, left=0.0, right=0.0)
            spec_disk_lambda = jnp.interp(
                spec_wave_obs, obs_wave, disk_obs_for_spectrum, left=0.0, right=0.0
            )
            spec_torus_lambda = jnp.interp(
                spec_wave_obs, obs_wave, torus_obs_for_spectrum, left=0.0, right=0.0
            )
            if host_capture_enabled:
                spec_capture_at_pixel = spec_host_capture_fraction_by_spectrum[spec_spectrum_index]
                spec_model_lambda = spec_model_lambda - spec_host_lambda + spec_capture_at_pixel * spec_host_lambda
                spec_host_lambda = spec_capture_at_pixel * spec_host_lambda
            spec_host_model_fluxes = _flambda_to_mjy(spec_wave_obs, spec_host_lambda)
            spec_disk_model_fluxes = _flambda_to_mjy(spec_wave_obs, spec_disk_lambda)
            spec_torus_model_fluxes = _flambda_to_mjy(spec_wave_obs, spec_torus_lambda)
            spec_model_fluxes = _flambda_to_mjy(spec_wave_obs, spec_model_lambda)
        # AGN variability between each spectrum epoch and the photometry. All AGN
        # parts except the narrow lines vary: the disk with a bluer-when-brighter
        # wavelength dependence, the torus here and the broad lines, Fe II and
        # Balmer continuum inside the spectral engine, each with its responsivity.
        # The host stays at the photometric state.
        if fit_agn and bool(cfg.likelihood.fit_spectrum_agn_variability):
            responsivity_parts = ["torus"]
            if include_spectral_features:
                if bool(cfg.agn.fit_lines and include_spectral_lines):
                    responsivity_parts += ["broad_uv", "broad_mgii", "broad_balmer"]
                if bool(cfg.agn.fit_feii):
                    responsivity_parts.append("feii")
                if bool(cfg.agn.fit_balmer_continuum):
                    responsivity_parts.append("balmer_continuum")
            spec_agn_variability = _sample_spectrum_agn_variability(
                cfg,
                prior_config,
                spec_wave_obs,
                redshift,
                spec_spectrum_index,
                len(context.spec_instruments),
                responsivity_parts=tuple(responsivity_parts),
            )
            agn_variability_index = spec_agn_variability["index"]
            agn_responsivity = spec_agn_variability["responsivity"]
            spec_disk_factor = spec_agn_variability["disk"]
            spec_pixel_log_amplitude = spec_agn_variability["pixel_log_amplitude"]
            spec_torus_factor = jnp.exp(agn_responsivity["torus"] * spec_pixel_log_amplitude)
            spec_model_fluxes = (
                spec_model_fluxes
                + (spec_disk_factor - 1.0) * spec_disk_model_fluxes
                + (spec_torus_factor - 1.0) * spec_torus_model_fluxes
            )
            spec_disk_model_fluxes = spec_disk_factor * spec_disk_model_fluxes
            spec_torus_model_fluxes = spec_torus_factor * spec_torus_model_fluxes
            spec_feature_variability_factors = {
                "line_broad": jnp.exp(
                    _broad_line_responsivity(agn_responsivity, spec_agn_variability["rest_wave"])
                    * spec_pixel_log_amplitude
                ),
                "feii": jnp.exp(agn_responsivity["feii"] * spec_pixel_log_amplitude),
                "balmer": jnp.exp(agn_responsivity["balmer_continuum"] * spec_pixel_log_amplitude),
            }
        # Point-source (AGN) fiber or slit loss for spectra not calibrated for it
        # (``SpectroscopyData.flux_calibration="aperture"`` with aperture and seeing).
        agn_capture = np.asarray(context.spec_agn_capture_fraction, dtype=float)
        if cfg.likelihood.use_host_capture_model and agn_capture.size and np.any(agn_capture < 1.0):
            pixel_agn_capture = jnp.asarray(agn_capture)[spec_spectrum_index]
            spec_model_fluxes = spec_model_fluxes + (pixel_agn_capture - 1.0) * (
                spec_disk_model_fluxes + spec_torus_model_fluxes
            )
            spec_disk_model_fluxes = pixel_agn_capture * spec_disk_model_fluxes
            spec_torus_model_fluxes = pixel_agn_capture * spec_torus_model_fluxes
            base_factors = spec_feature_variability_factors or {}
            spec_feature_variability_factors = {
                key: pixel_agn_capture * base_factors.get(key, 1.0) for key in ("line_broad", "feii", "balmer")
            }
        spec_continuum_model_fluxes = spec_model_fluxes
        # Gray flux-scale factor of each spectrum.
        fit_spectrum_scale = (
            cfg.photometry is not None
            if cfg.likelihood.fit_spectrum_scale is None
            else bool(cfg.likelihood.fit_spectrum_scale)
        )
        if fit_spectrum_scale:
            scale_prior = _prior_distribution(
                prior_config,
                "log_spectrum_scale",
                dist.Normal(
                    0.0,
                    np.log(10.0)
                    * cfg.likelihood.spectrum_scale_prior_sigma_dex,
                ),
            )
            n_spectra = len(context.spec_instruments)
            pivot_offset = _spectrum_continuum_log_pivot(
                spec_continuum_model_fluxes,
                spec_fluxes,
                spec_mask,
                spec_spectrum_index,
                n_spectra,
            )
            scale_distribution = (
                scale_prior.expand([n_spectra]).to_event(1)
                if n_spectra > 1
                else scale_prior
            )
            log_spectrum_scale = numpyro.sample(
                "log_spectrum_scale",
                scale_distribution,
                infer={
                    "jaxsedfit_additive_pivot": {
                        "offset": pivot_offset,
                        "auxiliary_name": "log_spectrum_continuum_pivot",
                    }
                },
            )
            spectrum_scale = jnp.exp(log_spectrum_scale)
        feature_amplitude_scale = (
            spectrum_scale[0]
            if jnp.ndim(spectrum_scale) > 0
            else spectrum_scale
        )
        # AGN emission lines, Fe II, Balmer continuum and custom components.
        if include_spectral_features:
            spectral_components = _evaluate_spectral_components(
                spec_wave_obs,
                redshift,
                spec_model_fluxes,
                cfg,
                context.spectral_prior_config,
                feii_template_wave_native,
                feii_template_flux_native,
                line_coverage_rest=spectral_line_activation_rest,
                feature_amplitude_scale=feature_amplitude_scale,
                include_lines=include_spectral_lines,
                instrumental_sigma_ln=_spectral_instrumental_sigma_ln(context),
                bal_continuum_mjy=spec_disk_model_fluxes,
                include_bal_components=include_spectral_bal,
                line_mask_coverage_rest=spectral_line_mask_coverage_rest,
                instrument_index=context.spec_spectrum_index,
                pixel_padding=context.spec_padding if context.spec_padding.size else None,
                line_amp_groups=context.spec_line_amp_groups if context.spec_line_amp_groups.size else None,
                variability_factors=spec_feature_variability_factors,
            )
            spectral_cfg = cfg.agn
            if host_capture_enabled and bool(
                spectral_cfg.fit_lines and include_spectral_lines
            ):
                spec_capture_at_pixel = spec_host_capture_fraction_by_spectrum[spec_spectrum_index]
                spectral_line_model_aperture = _apply_extended_capture(
                    spectral_components["lines"],
                    spectral_components["line_narrow"],
                    spec_capture_at_pixel,
                )
                spectral_total_aperture = (
                    spectral_components["continuum"]
                    + spectral_components["feii"]
                    + spectral_components["balmer"]
                    + spectral_line_model_aperture
                )
                spectral_components = {
                    **spectral_components,
                    "total": spectral_total_aperture,
                    "lines": spectral_line_model_aperture,
                    "line_narrow": spec_capture_at_pixel * spectral_components["line_narrow"],
                }
                numpyro.deterministic("spectral_line_model_aperture", spectral_line_model_aperture)
                numpyro.deterministic("spectral_line_model_narrow_aperture", spectral_components["line_narrow"])
            spectral_state = spectral_components["state"]
            line_coverage = None
            component_weight = None
            if jnp.size(spectral_state.get("line_amp_per_component", jnp.zeros(0))):
                line_coverage = _consistent_line_coverage(
                    context,
                    cfg,
                    spectral_state,
                    redshift,
                    line_wave,
                    line_blagn,
                    jnp.where(agn_type == 3, line_liner, line_sy2),
                )
                component_weight = line_coverage.component_covered
            # Render the sampled spectral-feature state on the SED grid as
            # well. These are the same posterior line, Fe II, and Balmer
            # models used by the spectrum, not rescaled native templates.
            from ..spectral.api import render_joint_feature_state

            spectral_sed_rendered = render_joint_feature_state(
                obs_wave,
                redshift,
                spectral_state
                if component_weight is None
                else {
                    **spectral_state,
                    # Plot only the fitted lines that enter the photometry.
                    "line_amp_per_component": jnp.asarray(spectral_state["line_amp_per_component"]) * component_weight,
                },
                config=spectral_components["component_config"],
                bal_continuum_mjy=_flambda_to_mjy(obs_wave, disk_obs_for_bal),
            )
            spectral_sed_lines_mjy = spectral_sed_rendered["lines"]
            sed_mjy_per_flambda = jnp.maximum(
                1.0e-10 / 299792458.0 * 1.0e29 * obs_wave**2,
                1.0e-30,
            )
            spectral_line_obs_sed = spectral_sed_lines_mjy / sed_mjy_per_flambda
            spectral_custom_continuum_obs_sed = (
                spectral_sed_rendered["custom_continuum"] / sed_mjy_per_flambda
            )
            spectral_bal_decrement_obs_sed = (
                spectral_sed_rendered["bal_decrement"] / sed_mjy_per_flambda
            )
            # Fe II and Balmer broadening are comparatively expensive FFTs.
            # Render them only for component predictions used by plotting, not
            # during every likelihood evaluation in MAP or NUTS.
            if include_components and (
                "feii_norm" in spectral_state or "balmer_norm" in spectral_state
            ):
                spectral_sed_smooth_mjy = render_joint_feature_state(
                    obs_wave,
                    redshift,
                    spectral_state,
                    config=spectral_components["component_config"],
                    feii_template_wave_rest=feii_template_wave_native,
                    feii_template_flux=feii_template_flux_native,
                )
                spectral_feii_obs_sed = spectral_sed_smooth_mjy["feii"] / sed_mjy_per_flambda
                spectral_balmer_obs_sed = spectral_sed_smooth_mjy["balmer"] / sed_mjy_per_flambda
            component_config = spectral_components["component_config"]
            if any(
                str(getattr(component, "metadata", {}).get("component_type", ""))
                == "bal_absorption"
                for component in getattr(component_config, "custom_components", ())
            ):
                active_bal_component_config = component_config
            coverage_kwargs = {} if line_coverage is None else {"coverage": line_coverage}
            spectral_broad_projection = _project_spectral_line_state_filters(
                context,
                spectral_state,
                redshift,
                broad_only=True,
                component_cfg=active_bal_component_config,
                component_weight=component_weight,
                return_per_line=need_broad_groups,
            )
            if need_broad_groups:
                spectral_broad_photometry, direct_per_line = spectral_broad_projection
                spectral_broad_group_photometry = _spectral_broad_group_fluxes(
                    direct_per_line, component_config
                )
            else:
                spectral_broad_photometry = spectral_broad_projection
            spectral_narrow_photometry_total = _project_spectral_line_state_filters(
                context, spectral_state, redshift, broad_only=False, component_weight=component_weight
            )
            spectral_narrow_photometry = spectral_narrow_photometry_total * host_capture_fraction
            spectral_line_photometry = spectral_broad_photometry + spectral_narrow_photometry
            spectral_custom_broad_photometry = jnp.zeros_like(pred_fluxes)
            spectral_custom_narrow_photometry_total = jnp.zeros_like(pred_fluxes)
            if (
                getattr(component_config, "custom_components", ())
                or getattr(component_config, "custom_line_components", ())
            ):
                (
                    spectral_custom_continuum_photometry,
                    spectral_custom_broad_photometry,
                    spectral_custom_narrow_photometry_total,
                ) = _project_spectral_custom_state_filters(
                    context,
                    spectral_state,
                    redshift,
                    component_config,
                    bal_continuum_mjy=_flambda_to_mjy(
                        context.packed_filter_curves_jax.wave,
                        jax.vmap(
                            lambda wave: jnp.interp(
                                wave,
                                obs_wave,
                                disk_obs_for_bal,
                                left=0.0,
                                right=0.0,
                            )
                        )(context.packed_filter_curves_jax.wave),
                    ),
                )
            spectral_custom_narrow_photometry = (
                spectral_custom_narrow_photometry_total * host_capture_fraction
            )
            spectral_feii_photometry, spectral_extrapolated_feii_photometry, spectral_balmer_photometry = _project_spectral_smooth_state_filters(
                context,
                spectral_state,
                redshift,
                spectral_components["component_config"],
                feii_template_wave_native,
                feii_template_flux_native,
                spectral_line_coverage_rest,
            )
            if bool(
                spectral_cfg.fit_lines and include_spectral_lines
            ):
                line_narrow_template = jnp.where(agn_type == 3, line_liner, line_sy2)
                spectral_extrapolated_broad_lumin, spectral_extrapolated_narrow_lumin, spectral_extrapolated_broad_width, spectral_extrapolated_narrow_width = (
                    _spectral_family_extrapolation(
                        context,
                        cfg,
                        spectral_state,
                        redshift,
                        luminosity_distance_m,
                        agn_screen,
                        igm,
                        line_wave,
                        line_blagn,
                        line_narrow_template,
                        **coverage_kwargs,
                    )
                )
                # ``_spectral_family_extrapolation`` returns integrated line
                # luminosities.  The native AGN projector expects the legacy
                # CIGALE amplitude convention (lambda L_lambda / 5100 A),
                # which would multiply these fluxes by ~5100*sqrt(2).
                # Use the flux-conserving integrated-luminosity projector.
                spectral_extrapolated_broad_projection = _project_integrated_local_line_filters(
                    context,
                    line_wave,
                    spectral_extrapolated_broad_lumin,
                    spectral_extrapolated_broad_width,
                    agn_screen,
                    redshift,
                    luminosity_distance_m,
                    igm,
                    spectral_state=spectral_state,
                    spectral_component_cfg=active_bal_component_config,
                    return_per_line=need_broad_groups,
                )
                if need_broad_groups:
                    spectral_extrapolated_broad_photometry, extrap_per_line = spectral_extrapolated_broad_projection
                    spectral_broad_group_photometry = (
                        spectral_broad_group_photometry
                        + _group_broad_line_fluxes(extrap_per_line, getattr(context.templates, "line_names", None))
                    )
                else:
                    spectral_extrapolated_broad_photometry = spectral_extrapolated_broad_projection
                spectral_extrapolated_narrow_total = _project_integrated_local_line_filters(
                    context,
                    line_wave,
                    spectral_extrapolated_narrow_lumin,
                    spectral_extrapolated_narrow_width,
                    agn_screen,
                    redshift,
                    luminosity_distance_m,
                    igm,
                )
                spectral_extrapolated_narrow_photometry = spectral_extrapolated_narrow_total * host_capture_fraction
            if need_broad_groups:
                spectral_broad_group_photometry = spectral_broad_group_photometry.at[:, -1].add(
                    spectral_custom_broad_photometry
                )
            shared_spectral_photometry = (
                spectral_line_photometry
                + spectral_custom_continuum_photometry
                + spectral_custom_broad_photometry
                + spectral_custom_narrow_photometry
                + spectral_feii_photometry
                + spectral_extrapolated_feii_photometry
                + spectral_balmer_photometry
                + spectral_extrapolated_broad_photometry
                + spectral_extrapolated_narrow_photometry
            )
            native_lines_in_agn = local_agn_line_fluxes
            if correct_agn_line_photometry and host_capture_enabled:
                # agn_fluxes holds the local native lines with only the
                # host-captured fraction of the narrow ones
                # (_apply_extended_capture); remove exactly that.
                native_lines_in_agn = local_agn_line_fluxes - (
                    agn_narrow_line_fluxes_total - captured_agn_narrow_line_fluxes
                )
            native_replaced_photometry = jnp.where(
                bool(spectral_cfg.fit_lines and include_spectral_lines),
                native_lines_in_agn,
                jnp.zeros_like(local_agn_line_fluxes),
            )
            spectral_photometry_adjustment = shared_spectral_photometry - native_replaced_photometry
            pred_fluxes = pred_fluxes + spectral_photometry_adjustment
            spec_model_fluxes = spectral_components["total"]
            spec_feii_fluxes = spectral_components["feii"]
        else:
            spec_feii_fluxes = jnp.zeros_like(spec_model_fluxes)
        pixel_spectrum_scale = spectrum_scale[spec_spectrum_index] if jnp.ndim(spectrum_scale) > 0 else spectrum_scale
        spec_model_fluxes = pixel_spectrum_scale * spec_model_fluxes
        # Spectral likelihood.
        spec_jitter_variance = _sample_spectral_jitter_variance(
            context.spectral_prior_config,
            spec_model_fluxes,
            pixel_spectrum_scale * spec_feii_fluxes,
            spec_errors,
            spec_mask,
        )
        spec_logl, spec_fit = spectroscopic_loglike(
            spec_model_fluxes,
            spec_fluxes,
            spec_errors,
            spec_mask,
            spec_jitter_variance,
            cfg.likelihood.spectrum_student_t_df,
            return_diagnostics=True,
        )
        numpyro.deterministic("spectrum_sigma_tot", spec_fit["sigma_total"])
        spec_chi2 = spec_fit["chi2"]
        spec_n_eff = spec_fit["n_eff"]
        spec_reduced_chi2 = spec_fit["reduced_chi2"]
        if add_likelihood:
            numpyro.factor("spectroscopy_loglike_factor", spec_logl)
    else:
        log_spectrum_scale = jnp.asarray(0.0, dtype=jnp.float64)
        spec_logl = jnp.asarray(0.0, dtype=jnp.float64)
    need_agn_fluxes = fit_agn and (
        include_components
        or force_component_fluxes
        or cfg.likelihood.variability_uncertainty
        or cfg.likelihood.fit_agn_systematics_width
        or cfg.likelihood.agn_systematics_width > 0.0
    )
    need_trans_fluxes = include_components or cfg.likelihood.attenuation_model_uncertainty
    # Component SEDs and fluxes for plotting and predictive products.
    if include_components:
        agn_obs = _redshift_to_obs(rest_wave, agn_rest * igm, obs_wave, redshift, luminosity_distance_m)
        host_stellar_obs = _redshift_to_obs(rest_wave, host_stellar_att_rest * igm, obs_wave, redshift, luminosity_distance_m)
        dust_obs = _redshift_to_obs(rest_wave, dust_rest * igm, obs_wave, redshift, luminosity_distance_m)
        nebular_obs = _redshift_to_obs(rest_wave, nebular_att_rest * igm, obs_wave, redshift, luminosity_distance_m)
        nebular_lines_obs = _redshift_to_obs(rest_wave, nebular_lines_att_rest * igm, obs_wave, redshift, luminosity_distance_m)
        nebular_continuum_obs = _redshift_to_obs(rest_wave, nebular_continuum_att_rest * igm, obs_wave, redshift, luminosity_distance_m)
        nebular_lines_local_obs_wave, nebular_lines_local_obs = _local_integrated_line_obs_sed(
            context,
            context.nebular_templates_jax.line_wave_a,
            nebular["line_lumin"],
            nebular["lines_width"],
            host_screen,
            redshift,
            luminosity_distance_m,
            igm,
        )
        total_local_obs = (
            jnp.interp(nebular_lines_local_obs_wave, obs_wave, total_obs, left=0.0, right=0.0)
            - jnp.interp(nebular_lines_local_obs_wave, obs_wave, nebular_lines_obs, left=0.0, right=0.0)
            + nebular_lines_local_obs
        )
        disk_obs = _redshift_to_obs(rest_wave, disk_att_rest * igm, obs_wave, redshift, luminosity_distance_m)
        torus_obs = _redshift_to_obs(rest_wave, torus_att_rest * igm, obs_wave, redshift, luminosity_distance_m)
        feii_obs = _redshift_to_obs(rest_wave, feii_att_rest * igm, obs_wave, redshift, luminosity_distance_m)
        line_obs = _redshift_to_obs(rest_wave, line_att_rest * igm, obs_wave, redshift, luminosity_distance_m)
        line_bl_obs = _redshift_to_obs(rest_wave, line_bl_att_rest * igm, obs_wave, redshift, luminosity_distance_m)
        line_nl_obs = _redshift_to_obs(rest_wave, line_nl_att_rest * igm, obs_wave, redshift, luminosity_distance_m)
        line_liner_obs = _redshift_to_obs(rest_wave, line_liner_att_rest * igm, obs_wave, redshift, luminosity_distance_m)
        balmer_obs = _redshift_to_obs(rest_wave, balmer_att_rest * igm, obs_wave, redshift, luminosity_distance_m)
        joint_line_rendering = bool(
            spectroscopy_enabled
            and include_spectral_features
            and include_spectral_lines
            and (
                cfg.agn.fit_lines
                or cfg.agn.custom_line_components
            )
        )
        joint_feii_rendering = bool(
            spectroscopy_enabled
            and True
            and include_spectral_features
            and cfg.agn.fit_feii
        )
        joint_balmer_rendering = bool(
            spectroscopy_enabled
            and True
            and include_spectral_features
            and cfg.agn.fit_balmer_continuum
        )
        plotted_total_obs = total_obs
        plotted_agn_obs = agn_obs
        if spectroscopy_enabled and True:
            plotted_total_obs = plotted_total_obs + spectral_custom_continuum_obs_sed
            plotted_agn_obs = plotted_agn_obs + spectral_custom_continuum_obs_sed
        if joint_line_rendering:
            # The photometric likelihood replaces the native GRAHSP AGN-line
            # template with the fitted spectral state.  Apply the same replacement
            # to the plotted continuous SED instead of leaving invisible
            # native UV lines in the black and AGN-total curves.
            replaced_line_obs = jnp.where(
                bool(cfg.agn.fit_lines),
                line_obs,
                jnp.zeros_like(line_obs),
            )
            plotted_total_obs = plotted_total_obs - replaced_line_obs + spectral_line_obs_sed
            plotted_agn_obs = plotted_agn_obs - replaced_line_obs + spectral_line_obs_sed
        if joint_feii_rendering:
            # Joint fitting disables the native SED Fe II component. Add the
            # fitted JAXQSOFit state back to the continuous plotted totals,
            # matching the component curve and photometric likelihood.
            plotted_total_obs = plotted_total_obs - feii_obs + spectral_feii_obs_sed
            plotted_agn_obs = plotted_agn_obs - feii_obs + spectral_feii_obs_sed
        if joint_balmer_rendering:
            # As above, use the fitted spectral Balmer continuum in the total
            # curves. This remains active in continuum-only warm-up stages.
            plotted_total_obs = plotted_total_obs - balmer_obs + spectral_balmer_obs_sed
            plotted_agn_obs = plotted_agn_obs - balmer_obs + spectral_balmer_obs_sed
        if joint_line_rendering and correct_nebular_line_photometry:
            # Locally rendered nebular profiles are plotted below.  Remove the
            # undersampled coarse-grid version from the continuous total first.
            plotted_total_obs = plotted_total_obs - nebular_lines_obs

        agn_broad_local_wave, agn_broad_local_obs = _local_integrated_line_obs_sed(
            context,
            line_wave,
            spectral_extrapolated_broad_lumin,
            spectral_extrapolated_broad_width,
            agn_screen,
            redshift,
            luminosity_distance_m,
            igm,
            spectral_state=spectral_state if active_bal_component_config is not None else None,
            spectral_component_cfg=active_bal_component_config,
        )
        agn_narrow_local_wave, agn_narrow_local_obs = _local_integrated_line_obs_sed(
            context,
            line_wave,
            spectral_extrapolated_narrow_lumin,
            spectral_extrapolated_narrow_width,
            agn_screen,
            redshift,
            luminosity_distance_m,
            igm,
        )
        agn_lines_local_obs_wave = jnp.concatenate([agn_broad_local_wave, agn_narrow_local_wave])
        agn_lines_local_obs = jnp.concatenate([agn_broad_local_obs, agn_narrow_local_obs])
        total_agn_lines_local_obs = jnp.concatenate(
            [
                jnp.where(
                    agn_broad_local_obs > 0.0,
                    jnp.interp(agn_broad_local_wave, obs_wave, plotted_total_obs, left=0.0, right=0.0)
                    + agn_broad_local_obs,
                    jnp.nan,
                ),
                jnp.where(
                    agn_narrow_local_obs > 0.0,
                    jnp.interp(agn_narrow_local_wave, obs_wave, plotted_total_obs, left=0.0, right=0.0)
                    + agn_narrow_local_obs,
                    jnp.nan,
                ),
            ]
        )
        total_local_obs = (
            jnp.interp(nebular_lines_local_obs_wave, obs_wave, plotted_total_obs, left=0.0, right=0.0)
            + nebular_lines_local_obs
        )
        if fast_projection_enabled:
            agn_fluxes = _project_rest_luminosity_filters(context, agn_rest)
            dust_fluxes = _project_rest_luminosity_filters(context, dust_rest)
            nebular_fluxes = _project_rest_luminosity_filters(context, nebular_att_rest)
            nebular_lines_fluxes = _project_rest_luminosity_filters(context, nebular_lines_att_rest)
            nebular_continuum_fluxes = _project_rest_luminosity_filters(context, nebular_continuum_att_rest)
            disk_fluxes = _project_rest_luminosity_filters(context, disk_att_rest)
            torus_fluxes = _project_rest_luminosity_filters(context, torus_att_rest)
            feii_fluxes = _project_rest_luminosity_filters(context, feii_att_rest)
            line_fluxes = _project_rest_luminosity_filters(context, line_att_rest)
            line_bl_fluxes = _project_rest_luminosity_filters(context, line_bl_att_rest)
            line_nl_fluxes = _project_rest_luminosity_filters(context, line_nl_att_rest)
            line_liner_fluxes = _project_rest_luminosity_filters(context, line_liner_att_rest)
            balmer_fluxes = _project_rest_luminosity_filters(context, balmer_att_rest)
            direct_attenuated_fluxes = _project_rest_luminosity_filters(context, direct_attenuated_rest)
            direct_intrinsic_fluxes = _project_rest_luminosity_filters(context, direct_intrinsic_rest)
        else:
            agn_fluxes = _project_filters(agn_obs, context.packed_filters_jax)
            dust_fluxes = _project_filters(dust_obs, context.packed_filters_jax)
            nebular_fluxes = _project_filters(nebular_obs, context.packed_filters_jax)
            nebular_lines_fluxes = _project_filters(nebular_lines_obs, context.packed_filters_jax)
            nebular_continuum_fluxes = _project_filters(nebular_continuum_obs, context.packed_filters_jax)
            disk_fluxes = _project_filters(disk_obs, context.packed_filters_jax)
            torus_fluxes = _project_filters(torus_obs, context.packed_filters_jax)
            feii_fluxes = _project_filters(feii_obs, context.packed_filters_jax)
            line_fluxes = _project_filters(line_obs, context.packed_filters_jax)
            line_bl_fluxes = _project_filters(line_bl_obs, context.packed_filters_jax)
            line_nl_fluxes = _project_filters(line_nl_obs, context.packed_filters_jax)
            line_liner_fluxes = _project_filters(line_liner_obs, context.packed_filters_jax)
            balmer_fluxes = _project_filters(balmer_obs, context.packed_filters_jax)
            direct_attenuated_obs = _redshift_to_obs(
                rest_wave, direct_attenuated_rest * igm, obs_wave, redshift, luminosity_distance_m
            )
            direct_intrinsic_obs = _redshift_to_obs(
                rest_wave, direct_intrinsic_rest * igm, obs_wave, redshift, luminosity_distance_m
            )
            direct_attenuated_fluxes = _project_filters(direct_attenuated_obs, context.packed_filters_jax)
            direct_intrinsic_fluxes = _project_filters(direct_intrinsic_obs, context.packed_filters_jax)
        trans_fluxes = _band_transmitted_fraction(direct_attenuated_fluxes, direct_intrinsic_fluxes)
        if correct_nebular_line_photometry:
            nebular_lines_fluxes = local_nebular_line_fluxes
            nebular_fluxes = nebular_continuum_fluxes + local_nebular_line_fluxes
        if correct_agn_line_photometry:
            agn_fluxes = agn_fluxes - coarse_agn_line_fluxes + local_agn_line_fluxes
            line_bl_fluxes = local_broad_line_fluxes
            line_nl_fluxes = local_narrow_line_fluxes
            line_fluxes = line_bl_fluxes + line_nl_fluxes
        if host_capture_enabled and fit_agn and include_sed_agn_features:
            agn_fluxes = _apply_extended_capture(agn_fluxes, agn_narrow_line_fluxes_total, host_capture_fraction)
            line_nl_fluxes = captured_agn_narrow_line_fluxes
            line_fluxes = line_bl_fluxes + line_nl_fluxes
    else:
        nebular_lines_local_obs_wave = jnp.zeros((1,), dtype=jnp.float64)
        nebular_lines_local_obs = jnp.zeros((1,), dtype=jnp.float64)
        total_local_obs = jnp.zeros((1,), dtype=jnp.float64)
        if need_agn_fluxes:
            agn_fluxes = band_fluxes(agn_rest)
            if correct_agn_line_photometry:
                agn_fluxes = agn_fluxes - coarse_agn_line_fluxes + local_agn_line_fluxes
        else:
            agn_fluxes = jnp.zeros_like(pred_fluxes)
        if host_capture_enabled and fit_agn and include_sed_agn_features and need_agn_fluxes:
            agn_fluxes = _apply_extended_capture(agn_fluxes, agn_narrow_line_fluxes_total, host_capture_fraction)
        if need_trans_fluxes:
            direct_attenuated_fluxes = band_fluxes(direct_attenuated_rest)
            direct_intrinsic_fluxes = band_fluxes(direct_intrinsic_rest)
            trans_fluxes = _band_transmitted_fraction(direct_attenuated_fluxes, direct_intrinsic_fluxes)
        else:
            trans_fluxes = jnp.ones_like(pred_fluxes)

    # Photometric likelihood. With spectral features, the AGN line, Fe II and Balmer
    # photometry come from the fitted spectral state.
    if spectral_engine_enabled and include_spectral_features:
        agn_fluxes = agn_fluxes + spectral_photometry_adjustment
        constant_agn_fluxes = (
            spectral_narrow_photometry
            + spectral_custom_narrow_photometry
            + spectral_extrapolated_narrow_photometry
        )
    else:
        constant_agn_fluxes = (
            captured_agn_narrow_line_fluxes
            if host_capture_enabled
            else agn_narrow_line_fluxes_total
        )
    variable_agn_fluxes = jnp.where(
        need_agn_fluxes,
        agn_fluxes - constant_agn_fluxes,
        jnp.zeros_like(pred_fluxes),
    )
    # Variable AGN component in the photometric variance term: each AGN part
    # weighted by its response to ln A (see ``LikelihoodConfig``).
    if fit_agn and cfg.likelihood.variability_uncertainty:
        if agn_variability_index is None:
            agn_variability_index = float(cfg.likelihood.agn_variability_index)
        if agn_responsivity is None:
            agn_responsivity = _agn_variability_responsivities(cfg, prior_config)
        band_rest_wave = jnp.maximum(filter_wavelength / jnp.maximum(1.0 + redshift, 1.0e-8), 1.0)
        disk_response = (
            band_rest_wave / float(cfg.likelihood.agn_variability_pivot_rest_a)
        ) ** (-agn_variability_index)
        spectral_lines_replace_native = bool(
            spectral_engine_enabled
            and include_spectral_features
            and cfg.agn.fit_lines
            and include_spectral_lines
        )
        if spectral_lines_replace_native:
            native_broad_band = jnp.zeros_like(pred_fluxes)
        elif correct_agn_line_photometry:
            native_broad_band = local_broad_line_fluxes
        else:
            native_broad_band = band_fluxes(line_bl_att_rest)
        broad_band = (
            native_broad_band
            + spectral_broad_photometry
            + spectral_custom_broad_photometry
            + spectral_extrapolated_broad_photometry
        )
        feii_band = band_fluxes(feii_att_rest) + spectral_feii_photometry + spectral_extrapolated_feii_photometry
        balmer_band = band_fluxes(balmer_att_rest) + spectral_balmer_photometry
        variability_component = (
            disk_response * band_fluxes(disk_att_rest)
            + _broad_line_responsivity(agn_responsivity, band_rest_wave) * broad_band
            + agn_responsivity["feii"] * feii_band
            + agn_responsivity["balmer_continuum"] * balmer_band
            + agn_responsivity["torus"] * band_fluxes(torus_att_rest)
        )
    else:
        variability_component = agn_fluxes
    numpyro.deterministic("variability_component_fluxes", variability_component)
    time_averaged_mask = cfg.photometry.time_averaged_mask if cfg.photometry is not None else ()
    s_mean = numpyro.sample("s_mean", dist.TruncatedNormal(0.05, 0.02, low=0.0)) if any(time_averaged_mask) else None
    photometry_inputs = dict(
        pred_fluxes=pred_fluxes,
        obs_fluxes=obs_fluxes,
        obs_errors=obs_errors,
        upper_limits=upper_limits,
        data_mask=data_mask,
        likelihood_family=cfg.likelihood.likelihood_family,
        student_t_df=cfg.likelihood.student_t_df,
        agn_component=agn_fluxes,
        variability_component=variability_component,
        agn_bol_lum_w=agn_bol_luminosity,
        agn_nev=cfg.likelihood.agn_nev,
        variability_uncertainty=cfg.likelihood.variability_uncertainty,
        attenuation_model_uncertainty=cfg.likelihood.attenuation_model_uncertainty,
        transmitted_fraction=trans_fluxes,
        lyman_break_uncertainty=cfg.likelihood.lyman_break_uncertainty,
        time_averaged_mask=time_averaged_mask,
        s_mean=s_mean,
        filter_wavelength=filter_wavelength,
        redshift=redshift,
        nebular_line_component=local_nebular_line_fluxes,
        local_nebular_line_uncertainty_dex=cfg.likelihood.local_nebular_line_uncertainty_dex,
    )
    logl, sed_chi2_diagnostics = photometric_loglike(
        **photometry_inputs,
        systematics_width=systematics_width,
        agn_systematics_width=agn_systematics_width,
        return_diagnostics=True,
    )
    numpyro.deterministic("photometry_sigma_total", sed_chi2_diagnostics["sigma_total"])
    sed_chi2 = sed_chi2_diagnostics["chi2"]
    sed_n_eff = sed_chi2_diagnostics["n_eff"]
    sed_reduced_chi2 = sed_chi2_diagnostics["reduced_chi2"]
    joint_n_eff = sed_n_eff + spec_n_eff
    joint_chi2_sum = jnp.where(sed_n_eff > 0.0, sed_chi2, 0.0) + jnp.where(
        spec_n_eff > 0.0,
        spec_chi2,
        0.0,
    )
    joint_chi2 = jnp.where(
        joint_n_eff > 0.0,
        joint_chi2_sum,
        jnp.asarray(jnp.nan, dtype=jnp.float64),
    )
    joint_reduced_chi2 = jnp.where(
        joint_n_eff > 0.0,
        joint_chi2_sum / jnp.maximum(joint_n_eff, 1.0e-30),
        jnp.asarray(jnp.nan, dtype=jnp.float64),
    )
    # Likelihood factor and the recorded outputs.
    if add_likelihood:
        numpyro.factor("photometry_loglike", logl)
    numpyro.deterministic("pred_fluxes", pred_fluxes)
    numpyro.deterministic(SpectralSites.MODEL_FLUX, spec_model_fluxes)
    numpyro.deterministic("variable_agn_fluxes", variable_agn_fluxes)
    numpyro.deterministic("constant_agn_fluxes", constant_agn_fluxes)
    numpyro.deterministic("spectral_line_photometry", spectral_line_photometry)
    numpyro.deterministic("spectral_feii_photometry", spectral_feii_photometry)
    numpyro.deterministic("spectral_extrapolated_feii_photometry", spectral_extrapolated_feii_photometry)
    numpyro.deterministic("spectral_balmer_photometry", spectral_balmer_photometry)
    numpyro.deterministic("spectral_extrapolated_broad_photometry", spectral_extrapolated_broad_photometry)
    if need_broad_groups:
        numpyro.deterministic("spectral_broad_group_photometry", spectral_broad_group_photometry)
    numpyro.deterministic("spectral_extrapolated_narrow_photometry", spectral_extrapolated_narrow_photometry)
    numpyro.deterministic("spectral_custom_continuum_photometry", spectral_custom_continuum_photometry)
    numpyro.deterministic("spectral_photometry_adjustment", spectral_photometry_adjustment)
    numpyro.deterministic("spectral_line_obs_sed", spectral_line_obs_sed)
    numpyro.deterministic("spectral_feii_obs_sed", spectral_feii_obs_sed)
    numpyro.deterministic("spectral_balmer_obs_sed", spectral_balmer_obs_sed)
    numpyro.deterministic("spectral_custom_continuum_obs_sed", spectral_custom_continuum_obs_sed)
    numpyro.deterministic("spectral_bal_decrement_obs_sed", spectral_bal_decrement_obs_sed)
    numpyro.deterministic(SpectralSites.CONTINUUM_FLUX, spec_continuum_model_fluxes)
    numpyro.deterministic(SpectralSites.HOST_FLUX, spec_host_model_fluxes)
    numpyro.deterministic(SpectralSites.DISK_FLUX, spec_disk_model_fluxes)
    numpyro.deterministic(SpectralSites.TORUS_FLUX, spec_torus_model_fluxes)
    numpyro.deterministic(SpectralSites.SCALE, spectrum_scale)
    numpyro.deterministic("log_spectrum_scale_fit", log_spectrum_scale)
    numpyro.deterministic("spectral_feature_amplitude_scale", feature_amplitude_scale)
    numpyro.deterministic("spectrum_host_capture_fraction", spec_host_capture_fraction_by_spectrum)
    numpyro.deterministic("spectroscopy_loglike", spec_logl)
    numpyro.deterministic("sed_chi2", sed_chi2)
    numpyro.deterministic("sed_n_eff", sed_n_eff)
    numpyro.deterministic("sed_reduced_chi2", sed_reduced_chi2)
    numpyro.deterministic("spectroscopy_chi2", spec_chi2)
    numpyro.deterministic("spectroscopy_n_eff", spec_n_eff)
    numpyro.deterministic("spectroscopy_reduced_chi2", spec_reduced_chi2)
    numpyro.deterministic("joint_chi2", joint_chi2)
    numpyro.deterministic("joint_n_eff", joint_n_eff)
    numpyro.deterministic("joint_reduced_chi2", joint_reduced_chi2)
    numpyro.deterministic("fracAGN_5100_fit", fracagn_5100)
    numpyro.deterministic("log_agn_amp_fit", log_agn_amp)
    numpyro.deterministic("log_disk_luminosity_fit", _safe_log10(l_agn_lambda_5100))
    numpyro.deterministic("log_agn_bol_luminosity_fit", _safe_log10(agn_bol_luminosity))
    # "Dereddened" luminosities correct the AGN for the host and nuclear screens; "attenuated"
    # ones are what an observer would measure from the AGN continuum without that correction.
    agn_transmission_5100 = jnp.interp(5100.0, rest_wave, agn_att_factor)
    agn_nuclear_transmission_5100 = jnp.interp(
        5100.0, rest_wave, 10 ** (ebv_agn * attenuation_curve / -2.5)
    )
    agn_l5100 = agn_bol_luminosity / AGN_BOLOMETRIC_CORRECTION_5100
    numpyro.deterministic("agn_transmission_5100_fit", agn_transmission_5100)
    numpyro.deterministic("agn_nuclear_transmission_5100_fit", agn_nuclear_transmission_5100)
    numpyro.deterministic("log_agn_l5100_dereddened_fit", _safe_log10(agn_l5100))
    numpyro.deterministic("log_agn_l5100_attenuated_fit", _safe_log10(agn_l5100 * agn_transmission_5100))
    numpyro.deterministic("log_agn_bol_luminosity_dereddened_fit", _safe_log10(agn_bol_luminosity))
    numpyro.deterministic(
        "log_agn_bol_luminosity_attenuated_fit", _safe_log10(agn_bol_luminosity * agn_transmission_5100)
    )
    # Chimera truth uses the uncorrected SDSS QSO luminosity, added without a host screen;
    # compare it using only fitted nuclear attenuation.
    numpyro.deterministic(
        "log_agn_bol_luminosity_nuclear_attenuated_fit",
        _safe_log10(agn_bol_luminosity * agn_nuclear_transmission_5100),
    )
    numpyro.deterministic("agn_variability_nev", _agn_variability_nev(agn_bol_luminosity, cfg.likelihood.agn_nev))
    numpyro.deterministic("transmitted_fraction_fluxes", trans_fluxes)
    numpyro.deterministic("host_total_fluxes", host_fluxes_total)
    numpyro.deterministic("host_capture_source_fluxes", host_capture_source_fluxes)
    numpyro.deterministic("captured_host_dust_fluxes", captured_host_dust_fluxes)
    numpyro.deterministic("agn_narrow_line_fluxes_total", agn_narrow_line_fluxes_total)
    numpyro.deterministic("captured_agn_narrow_line_fluxes", captured_agn_narrow_line_fluxes)
    numpyro.deterministic("extended_capture_source_fluxes", extended_capture_source_fluxes)
    numpyro.deterministic("captured_extended_source_fluxes", captured_extended_source_fluxes)
    numpyro.deterministic("host_capture_fraction_fluxes", host_capture_fraction)
    numpyro.deterministic("log_host_capture_scale_arcsec_fit", log_host_capture_scale_arcsec)
    numpyro.deterministic("host_capture_slope_fit", host_capture_slope)
    numpyro.deterministic("formed_stellar_mass", host_state["formed_mass"])
    numpyro.deterministic("surviving_mass_fraction", host_state["surviving_mass_fraction"])
    numpyro.deterministic("gal_lgmet_fit", host_state["gal_lgmet"])
    numpyro.deterministic("gal_lgmet_scatter_fit", host_state["gal_lgmet_scatter"])
    numpyro.deterministic("sfh_age_gyr_fit", host_state["sfh_age_gyr"])
    numpyro.deterministic("sfh_tau_gyr_fit", host_state["sfh_tau_gyr"])
    numpyro.deterministic("log_sfr_fit", _safe_log10(host_state["current_sfr"]))
    numpyro.deterministic("sfh_burst_fraction_fit", host_state.get("sfh_burst_fraction", 0.0))
    numpyro.deterministic("sfh_burst_age_gyr_fit", host_state.get("sfh_burst_age_gyr", 0.0))
    numpyro.deterministic("sfh_burst_tau_gyr_fit", host_state.get("sfh_burst_tau_gyr", 0.0))
    numpyro.deterministic("log_dust_luminosity_fit", _safe_log10(dust_luminosity))
    numpyro.deterministic("dust_alpha_fit", dust_alpha)
    numpyro.deterministic("dust_umin_fit", dust_umin)
    numpyro.deterministic("nebular_logU_fit", nebular["logU"])
    numpyro.deterministic("nebular_zgas_fit", nebular["zgas"])
    numpyro.deterministic("nebular_ne_fit", nebular["ne"])
    numpyro.deterministic("nebular_f_esc_fit", nebular["f_esc"])
    numpyro.deterministic("nebular_f_dust_fit", nebular["f_dust"])
    numpyro.deterministic("nebular_f_dust_fraction_fit", nebular.get("f_dust_fraction", nebular["f_dust"]))
    numpyro.deterministic("nebular_lines_width_fit", nebular["lines_width"])
    numpyro.deterministic("nebular_line_scale_fit", nebular["line_scale"])
    numpyro.deterministic("nebular_corr_fit", nebular["corr"])
    numpyro.deterministic("nebular_n_ly_young_fit", nebular["n_ly_young"])
    numpyro.deterministic("nebular_n_ly_old_fit", nebular["n_ly_old"])
    numpyro.deterministic("rest_wave", rest_wave)
    numpyro.deterministic("obs_wave", obs_wave)
    numpyro.deterministic(SpectralSites.WAVELENGTH_OBS, spec_wave_obs)
    numpyro.deterministic(SpectralSites.SPECTRUM_INDEX, spec_spectrum_index)
    numpyro.deterministic(SpectralSites.REDSHIFT, redshift)
    if include_components:
        numpyro.deterministic("host_age_weights", host_state["host_age_weights"])
        numpyro.deterministic("host_lgmet_weights", host_state["host_lgmet_weights"])
        numpyro.deterministic("host_ssp_weights", host_state["host_ssp_weights"])
        numpyro.deterministic("gal_sfr_table", host_state["gal_sfr_table"])
        numpyro.deterministic("gal_smh_table", host_state["gal_smh_table"])
        numpyro.deterministic("total_rest_sed", total_rest)
        numpyro.deterministic("agn_rest_sed", agn_rest)
        numpyro.deterministic("host_rest_sed", host_stellar_att_rest)
        numpyro.deterministic("host_total_rest_sed", gal_att_rest)
        numpyro.deterministic("host_absorbed_rest_sed", host_absorbed_rest)
        numpyro.deterministic("dust_rest_sed", dust_rest)
        numpyro.deterministic("nebular_rest_sed", nebular_att_rest)
        numpyro.deterministic("nebular_lines_rest_sed", nebular_lines_att_rest)
        numpyro.deterministic("nebular_continuum_rest_sed", nebular_continuum_att_rest)
        numpyro.deterministic("nebular_absorption_rest_sed", nebular["absorption_rest"])
        numpyro.deterministic("disk_rest_sed", disk_att_rest)
        numpyro.deterministic("torus_rest_sed", torus_att_rest)
        numpyro.deterministic("feii_rest_sed", feii_att_rest)
        numpyro.deterministic("line_rest_sed", line_att_rest)
        numpyro.deterministic("line_bl_rest_sed", line_bl_att_rest)
        numpyro.deterministic("line_nl_rest_sed", line_nl_att_rest)
        numpyro.deterministic("line_liner_rest_sed", line_liner_att_rest)
        numpyro.deterministic("balmer_rest_sed", balmer_att_rest)
        numpyro.deterministic("agn_fluxes", agn_fluxes)
        numpyro.deterministic("host_fluxes", host_fluxes)
        numpyro.deterministic("dust_fluxes", dust_fluxes)
        numpyro.deterministic("nebular_fluxes", nebular_fluxes)
        numpyro.deterministic("nebular_lines_fluxes", nebular_lines_fluxes)
        numpyro.deterministic("nebular_continuum_fluxes", nebular_continuum_fluxes)
        numpyro.deterministic("disk_fluxes", disk_fluxes)
        numpyro.deterministic("torus_fluxes", torus_fluxes)
        numpyro.deterministic("feii_fluxes", feii_fluxes)
        numpyro.deterministic("line_fluxes", line_fluxes)
        numpyro.deterministic("line_bl_fluxes", line_bl_fluxes)
        numpyro.deterministic("line_nl_fluxes", line_nl_fluxes)
        numpyro.deterministic("line_liner_fluxes", line_liner_fluxes)
        numpyro.deterministic("balmer_fluxes", balmer_fluxes)
        numpyro.deterministic("total_obs_sed", plotted_total_obs)
        numpyro.deterministic("total_local_lines_obs_wave", nebular_lines_local_obs_wave)
        numpyro.deterministic("total_local_lines_obs_sed", total_local_obs)
        numpyro.deterministic("total_agn_lines_local_obs_wave", agn_lines_local_obs_wave)
        numpyro.deterministic("total_agn_lines_local_obs_sed", total_agn_lines_local_obs)
        numpyro.deterministic("agn_lines_local_obs_wave", agn_lines_local_obs_wave)
        numpyro.deterministic("agn_lines_local_obs_sed", agn_lines_local_obs)
        numpyro.deterministic("agn_obs_sed", plotted_agn_obs)
        numpyro.deterministic("host_obs_sed", host_stellar_obs)
        numpyro.deterministic("host_total_obs_sed", host_obs)
        numpyro.deterministic("dust_obs_sed", dust_obs)
        numpyro.deterministic("nebular_obs_sed", nebular_obs)
        numpyro.deterministic("nebular_lines_obs_sed", nebular_lines_obs)
        numpyro.deterministic("nebular_lines_local_obs_wave", nebular_lines_local_obs_wave)
        numpyro.deterministic("nebular_lines_local_obs_sed", nebular_lines_local_obs)
        numpyro.deterministic("nebular_continuum_obs_sed", nebular_continuum_obs)
        numpyro.deterministic("disk_obs_sed", disk_obs)
        numpyro.deterministic("torus_obs_sed", torus_obs)
        numpyro.deterministic("feii_obs_sed", feii_obs)
        numpyro.deterministic("line_obs_sed", line_obs)
        numpyro.deterministic("line_bl_obs_sed", line_bl_obs)
        numpyro.deterministic("line_nl_obs_sed", line_nl_obs)
        numpyro.deterministic("line_liner_obs_sed", line_liner_obs)
        numpyro.deterministic("balmer_obs_sed", balmer_obs)

    if not return_state:
        return None

    state = {
        "pred_fluxes": pred_fluxes,
        "pred_spectrum_fluxes": spec_model_fluxes,
        "spec_continuum_model_fluxes": spec_continuum_model_fluxes,
        "spec_host_model_fluxes": spec_host_model_fluxes,
        "spec_disk_model_fluxes": spec_disk_model_fluxes,
        "spec_torus_model_fluxes": spec_torus_model_fluxes,
        "agn_fluxes": agn_fluxes,
        "host_fluxes": host_fluxes,
        "host_total_fluxes": host_fluxes_total,
        "host_capture_source_fluxes": host_capture_source_fluxes,
        "captured_host_dust_fluxes": captured_host_dust_fluxes,
        "dust_fluxes": dust_fluxes if include_components else jnp.zeros_like(pred_fluxes),
        "nebular_fluxes": nebular_fluxes if include_components else jnp.zeros_like(pred_fluxes),
        "nebular_lines_fluxes": nebular_lines_fluxes if include_components else jnp.zeros_like(pred_fluxes),
        "nebular_continuum_fluxes": nebular_continuum_fluxes if include_components else jnp.zeros_like(pred_fluxes),
        "rest_wave": rest_wave,
        "obs_wave": obs_wave,
        "redshift_fit": redshift,
        "photometry_loglike": logl,
        "spectroscopy_loglike": spec_logl,
        "sed_chi2": sed_chi2,
        "sed_n_eff": sed_n_eff,
        "sed_reduced_chi2": sed_reduced_chi2,
        "spectroscopy_chi2": spec_chi2,
        "spectroscopy_n_eff": spec_n_eff,
        "spectroscopy_reduced_chi2": spec_reduced_chi2,
        "joint_chi2": joint_chi2,
        "joint_n_eff": joint_n_eff,
        "joint_reduced_chi2": joint_reduced_chi2,
    }
    if include_components:
        state.update(
            {
                "total_rest_sed": total_rest,
                "agn_rest_sed": agn_rest,
                "host_rest_sed": host_stellar_att_rest,
                "host_total_rest_sed": gal_att_rest,
                "dust_rest_sed": dust_rest,
                "nebular_rest_sed": nebular_att_rest,
                "total_obs_sed": plotted_total_obs,
                "total_local_lines_obs_wave": nebular_lines_local_obs_wave,
                "total_local_lines_obs_sed": total_local_obs,
                "total_agn_lines_local_obs_wave": agn_lines_local_obs_wave,
                "total_agn_lines_local_obs_sed": total_agn_lines_local_obs,
                "agn_lines_local_obs_wave": agn_lines_local_obs_wave,
                "agn_lines_local_obs_sed": agn_lines_local_obs,
                "agn_obs_sed": plotted_agn_obs,
                "host_obs_sed": host_stellar_obs,
                "host_total_obs_sed": host_obs,
                "dust_obs_sed": dust_obs,
                "nebular_obs_sed": nebular_obs,
                "nebular_lines_obs_sed": nebular_lines_obs,
                "nebular_lines_local_obs_wave": nebular_lines_local_obs_wave,
                "nebular_lines_local_obs_sed": nebular_lines_local_obs,
                "nebular_continuum_obs_sed": nebular_continuum_obs,
                "disk_obs_sed": disk_obs,
                "torus_obs_sed": torus_obs,
                "feii_obs_sed": feii_obs,
                "line_obs_sed": line_obs,
                "line_bl_obs_sed": line_bl_obs,
                "line_nl_obs_sed": line_nl_obs,
                "line_liner_obs_sed": line_liner_obs,
                "balmer_obs_sed": balmer_obs,
            }
        )
    return state


def grahsp_photometric_model(
    context: ModelContext,
    include_components: bool = False,
    include_sed_agn_features: bool = True,
    include_spectral_features: bool = True,
    include_spectral_lines: bool = True,
    force_component_fluxes: bool = False,
    include_spectral_bal: bool = True,
):
    """NumPyro model for one jaxsedfit photometric fit or predictive expansion.

    Parameters
    ----------
    context : ModelContext
        Preloaded model context (data, templates, caches, and fit config).
    include_components : bool
        If True, compute per-component observed SEDs and band fluxes for diagnostics.
    include_sed_agn_features : bool
        Whether the native SED AGN features (emission lines, Fe II, Balmer continuum)
        are included.
    include_spectral_features : bool
        Whether detailed spectral-engine features (Fe II, Balmer continuum, custom
        components) are evaluated.
    include_spectral_lines : bool
        Whether detailed broad and narrow spectral emission lines are active.
    force_component_fluxes : bool
        Compute component band fluxes even when the likelihood does not need
        them. Used by lightweight posterior prediction products.
    include_spectral_bal : bool
        Whether BAL absorption custom components are active.
    """
    return evaluate_photometric_state(
        context,
        include_components=include_components,
        include_sed_agn_features=include_sed_agn_features,
        include_spectral_features=include_spectral_features,
        include_spectral_lines=include_spectral_lines,
        include_spectral_bal=include_spectral_bal,
        force_component_fluxes=force_component_fluxes,
        add_likelihood=True,
        return_state=False,
    )


def sed_numpyro_model(
    context: ModelContext,
    include_components: bool = False,
    include_sed_agn_features: bool = True,
    include_spectral_features: bool = True,
    include_spectral_lines: bool = True,
    include_spectral_bal: bool = True,
):
    """NumPyro SED model for one configured ``jaxsedfit`` target.

    This is the preferred public name for the low-level NumPyro model. The
    historical name :func:`grahsp_photometric_model` remains available as a
    compatibility alias.

    Parameters
    ----------
    context : ModelContext
        Preloaded model context (data, templates, caches, and fit config).
    include_components : bool
        If True, compute per-component observed SEDs and band fluxes for diagnostics.
    include_sed_agn_features : bool
        Whether the native SED AGN features (emission lines, Fe II, Balmer continuum)
        are included.
    include_spectral_features : bool
        Whether detailed spectral-engine features (Fe II, Balmer continuum, custom
        components) are evaluated.
    include_spectral_lines : bool
        Whether detailed broad and narrow spectral emission lines are active.
    include_spectral_bal : bool
        Whether BAL absorption custom components are active.
    """
    return grahsp_photometric_model(
        context,
        include_components=include_components,
        include_sed_agn_features=include_sed_agn_features,
        include_spectral_features=include_spectral_features,
        include_spectral_lines=include_spectral_lines,
        include_spectral_bal=include_spectral_bal,
    )


def evaluate_sed_model(
    context: ModelContext,
    include_components: bool = False,
    include_sed_agn_features: bool = True,
    include_spectral_features: bool = True,
    add_likelihood: bool = True,
    return_state: bool = True,
    force_component_fluxes: bool = False,
    include_spectral_lines: bool = True,
    include_spectral_bal: bool = True,
):
    """Evaluate the SED model state for a configured target.

    This is the preferred public name for deterministic model evaluation. It
    delegates to :func:`evaluate_photometric_state`, which is kept for
    compatibility with earlier releases.

    Parameters
    ----------
    context : ModelContext
        Preloaded model context (data, templates, caches, and fit config).
    include_components : bool
        If True, compute per-component observed SEDs and band fluxes for diagnostics.
    include_sed_agn_features : bool
        Whether the native SED AGN features (emission lines, Fe II, Balmer continuum)
        are included.
    include_spectral_features : bool
        Whether detailed spectral-engine features (Fe II, Balmer continuum, custom
        components) are evaluated.
    include_spectral_lines : bool
        Whether detailed broad and narrow spectral emission lines are active.
    include_spectral_bal : bool
        Whether BAL absorption custom components are active.
    add_likelihood : bool
        If True, add the photometric and spectroscopic log-likelihood factors to the
        trace.
    return_state : bool
        If True, return the dictionary of model products; otherwise return None.
    force_component_fluxes : bool
        Compute component band fluxes even when the likelihood does not need them.
    """
    return evaluate_photometric_state(
        context,
        include_components=include_components,
        include_sed_agn_features=include_sed_agn_features,
        include_spectral_features=include_spectral_features,
        include_spectral_lines=include_spectral_lines,
        include_spectral_bal=include_spectral_bal,
        add_likelihood=add_likelihood,
        return_state=return_state,
        force_component_fluxes=force_component_fluxes,
    )


def photometric_log_likelihood(*args, **kwargs):
    """Return the photometric log likelihood for one model/data comparison.

    Parameters
    ----------
    *args : tuple
        Additional positional arguments.
    **kwargs : dict
        Additional keyword arguments.
    """
    return photometric_loglike(*args, **kwargs)


def spectroscopic_log_likelihood(*args, **kwargs):
    """Return the spectroscopic log likelihood for one model/data comparison.

    Parameters
    ----------
    *args : tuple
        Additional positional arguments.
    **kwargs : dict
        Additional keyword arguments.
    """
    return spectroscopic_loglike(*args, **kwargs)
