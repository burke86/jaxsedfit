"""ModelContext and build_model_context: everything the model needs, precomputed once per object."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import jax.numpy as jnp
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.cosmology import FlatLambdaCDM

from ..config import ApertureContrast, FitConfig, PhotometryData
from .bandpasses import (
    _FIXED_LOCAL_LINE_PROJECTION_CACHE,
    _REDSHIFT_PROJECTION_CACHE,
    FixedLocalLineProjectionCacheJax,
    LoadedFilter,
    PackedFilterCurvesJax,
    PackedFilters,
    PackedFiltersJax,
    RedshiftProjectionCacheJax,
    _build_fixed_filter_projection_matrices,
    _build_fixed_local_line_projection_cache_jax,
    _build_redshift_projection_cache_jax,
    _get_sfd_query,
    _load_filter_responses,
    _mw_band_attenuation_factor,
    _mw_pixel_attenuation_factor,
    _pack_filter_curves_jax,
    _pack_loaded_filters,
    _pack_loaded_filters_jax,
    _prepare_loaded_filter,
)
from .igm import (
    IGMCacheJax,
    IGMRedshiftTableJax,
    _build_fixed_igm_jax,
    _build_igm_cache_jax,
    _build_igm_redshift_table_jax,
)
from .nebular import (
    _FIXED_LOCAL_NEBULAR_LINE_PROJECTION_CACHE,
    FixedLocalNebularLineProjectionCacheJax,
    NebularRestTemplatesJax,
    NebularTemplatesJax,
    _build_fixed_local_nebular_line_projection_cache_jax,
    _build_fixed_nebular_line_profile,
    _build_nebular_rest_templates_jax,
    _load_nebular_templates_jax,
)
from .spectral_data import (
    LINE_COVERAGE_GRID_SIZE,
    SPEC_CAPTURE_LOG_R_GRID,
    _build_spectral_prior_config,
    _fix_line_table_amplitudes,
    spectral_aperture_capture_tables,
    spectral_coverage_rest,
    spectral_line_coverage_table,
    usable_spectral_pixels,
)
from .ssp import (
    HostBasis,
    HostBasisJax,
    SSPData,
    _build_host_basis,
    _build_host_basis_jax,
    _empty_host_basis,
    _empty_host_basis_jax,
    _empty_ssp_data,
    load_cached_ssp_data,
)
from .templates import LoadedTemplates, _build_rest_template_cache, _load_templates


@dataclass
class ModelContext:
    """Static arrays and metadata required by one jaxsedfit model evaluation."""
    fit_config: FitConfig
    rest_wave: np.ndarray
    obs_wave: np.ndarray
    ssp_data: SSPData
    host_basis: HostBasis
    host_basis_jax: HostBasisJax
    spec_host_basis_jax: HostBasisJax | None
    spec_rest_wave_jax: jnp.ndarray
    t_obs_gyr: float
    luminosity_distance_m: float
    gal_t_table: np.ndarray
    filters: list[LoadedFilter]
    packed_filters: PackedFilters
    packed_filters_jax: PackedFiltersJax
    packed_filter_curves_jax: PackedFilterCurvesJax
    igm_cache_jax: IGMCacheJax
    templates: LoadedTemplates
    nebular_templates_jax: NebularTemplatesJax
    nebular_rest_templates_jax: NebularRestTemplatesJax
    rest_wave_jax: jnp.ndarray
    obs_wave_jax: jnp.ndarray
    filter_effective_wavelength_jax: jnp.ndarray
    feii_template_on_rest_jax: jnp.ndarray
    dust_alpha_grid_jax: jnp.ndarray
    dust_lumin_rest_jax: jnp.ndarray
    dl07_umin_grid_jax: jnp.ndarray
    dl07_qpah_grid_jax: jnp.ndarray
    dl07_single_u_rest_jax: jnp.ndarray
    dl07_powerlaw_rest_jax: jnp.ndarray
    fixed_nebular_line_profile_jax: jnp.ndarray | None
    fixed_redshift_jax: jnp.ndarray | None
    fixed_luminosity_distance_m_jax: jnp.ndarray | None
    fixed_igm_jax: jnp.ndarray | None
    fixed_filter_projection_jax: jnp.ndarray | None
    fixed_scalar_filter_projection_jax: jnp.ndarray | None
    fixed_local_line_projection_cache_jax: FixedLocalLineProjectionCacheJax | None
    fixed_local_nebular_line_projection_cache_jax: FixedLocalNebularLineProjectionCacheJax | None
    redshift_projection_cache_jax: RedshiftProjectionCacheJax | None
    fluxes: np.ndarray
    errors: np.ndarray
    upper_limits: np.ndarray
    data_mask: np.ndarray
    positive_detected_mask: np.ndarray
    effective_spatial_scale_arcsec: np.ndarray
    photometry_total_capture: np.ndarray
    # True for bands whose spatial scale is the Gaussian-PSF effective radius
    # (finite positive PSF FWHM, no aperture diameter, not total flux).
    photometry_psf_scale: np.ndarray
    spec_wave_obs: np.ndarray
    spec_fluxes: np.ndarray
    spec_errors: np.ndarray
    spec_mask: np.ndarray
    spec_spectrum_index: np.ndarray
    spec_effective_spatial_scale_arcsec: np.ndarray
    spec_aperture_diameter_arcsec: np.ndarray
    # Host capture fraction of each spectrum on SPEC_CAPTURE_LOG_R_GRID (ln host
    # scale in arcsec), shape (n_spectra, n_grid), and the AGN (point-source)
    # capture fraction of each spectrum.
    spec_host_capture_table: np.ndarray
    spec_agn_capture_fraction: np.ndarray
    spec_instruments: tuple[str, ...]
    spec_resolving_power: np.ndarray
    spectral_prior_config: Mapping[str, Any] | None
    mw_ebv: float
    aperture_contrast: ApertureContrast | None = None
    contrast_mw_transmission: float = 1.0
    igm_redshift_table_jax: IGMRedshiftTableJax | None = None
    # Whether any spectral pixel is usable, and their rest-frame (min, max) coverage
    # widened by agn.line_coverage_margin_kms (NaN without spectra or for fitted redshift).
    spec_has_data: bool = False
    spec_line_coverage_rest: np.ndarray = field(default_factory=lambda: np.full(2, np.nan))
    # True for masked pixels appended to give spectra a common length (fit_batch).
    spec_padding: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    # Fraction of a broad / narrow line profile on valid pixels against observed
    # ln(wavelength) (see ``spectral_line_coverage_table``): grid (start, step) and
    # values, shape (2, LINE_COVERAGE_GRID_SIZE).
    spec_line_coverage_grid: np.ndarray = field(default_factory=lambda: np.array([0.0, 1.0]))
    spec_line_coverage_fraction: np.ndarray = field(
        default_factory=lambda: np.zeros((2, LINE_COVERAGE_GRID_SIZE))
    )
    # With agn.line_activation_rest: this object's (init, min, max) tied-line group
    # amplitudes, which replace the placeholders left in the shared line table.
    spec_line_amp_groups: np.ndarray = field(default_factory=lambda: np.zeros((3, 0)))


def clear_per_object_caches() -> None:
    """Drop cached arrays that depend on an object's redshift.

    These caches speed up refitting the same object, but they gain an entry (tens of
    MB) for every distinct redshift, so long runs over many objects should clear them
    periodically; :func:`jaxsedfit.fit_batch` does so after each chunk. Model contexts
    that were already built keep their own references and are unaffected.
    """
    _REDSHIFT_PROJECTION_CACHE.clear()
    _FIXED_LOCAL_LINE_PROJECTION_CACHE.clear()
    _FIXED_LOCAL_NEBULAR_LINE_PROJECTION_CACHE.clear()


def build_model_context(cfg: FitConfig, spec_pad_to: Sequence[int] | None = None) -> ModelContext:
    """Construct the static context consumed by the jaxsedfit NumPyro model.

    Parameters
    ----------
    cfg : FitConfig
        Fit configuration; validated before the context is built.
    spec_pad_to : sequence of int, optional
        Pixel count to pad each spectrum to with masked pixels that continue its
        log-wavelength spacing, so contexts of different objects stack
        (:func:`jaxsedfit.fit_batch`). Padding does not change the model on the
        real pixels.
    """
    cfg.validate()
    photometry = cfg.photometry or PhotometryData(filter_names=(), fluxes=(), errors=())
    raw_fluxes = np.asarray(photometry.fluxes, dtype=float)
    raw_errors = np.asarray(photometry.errors, dtype=float)
    fluxes = np.asarray(raw_fluxes, dtype=float)
    errors = np.asarray(raw_errors, dtype=float)
    upper_limits = np.asarray(photometry.is_upper_limit if photometry.is_upper_limit is not None else np.zeros_like(fluxes, dtype=bool), dtype=bool)
    data_mask = (~upper_limits) & np.isfinite(raw_fluxes) & np.isfinite(raw_errors) & (raw_errors > 0.0)
    positive_detected_mask = (~upper_limits) & np.isfinite(raw_fluxes) & (raw_fluxes > 0.0)
    psf_fwhm_arcsec = np.asarray(
        photometry.psf_fwhm_arcsec if photometry.psf_fwhm_arcsec is not None else np.full_like(fluxes, np.nan, dtype=float),
        dtype=float,
    )
    aperture_diameter_arcsec = np.asarray(
        photometry.aperture_diameter_arcsec if photometry.aperture_diameter_arcsec is not None else np.full_like(fluxes, np.nan, dtype=float),
        dtype=float,
    )
    # Put circular apertures and Gaussian PSFs on the same effective-radius
    # coordinate.  For a Gaussian, sqrt(2) * sigma encloses 1 - exp(-1) of
    # the light, matching the characteristic radius used by the capture law.
    psf_effective_radius_arcsec = np.sqrt(2.0) * psf_fwhm_arcsec / 2.354820045
    has_phot_aperture = np.isfinite(aperture_diameter_arcsec) & (aperture_diameter_arcsec > 0.0)
    effective_spatial_scale_arcsec = np.where(
        has_phot_aperture,
        0.5 * aperture_diameter_arcsec,
        psf_effective_radius_arcsec,
    )
    photometry_methods = np.asarray(
        photometry.photometry_method
        if photometry.photometry_method is not None
        else [None] * len(fluxes),
        dtype=object,
    )
    # Total-flux methods capture the whole host. Unlabeled, "catalog" and
    # "unknown" bands without a spatial scale are also taken as total flux; only
    # bands labeled psf/aperture/fiber without a scale get a free capture fraction.
    has_phot_scale = np.isfinite(effective_spatial_scale_arcsec) & (effective_spatial_scale_arcsec > 0.0)
    photometry_psf_scale = (
        ~has_phot_aperture & has_phot_scale
        & ~np.isin(photometry_methods, ("aperture", "fiber"))
    )
    photometry_total_capture = np.isin(
        photometry_methods,
        ("profile", "auto", "model", "cmodel", "petrosian"),
    ) | (~np.isin(photometry_methods, ("psf", "aperture", "fiber")) & ~has_phot_scale)
    fluxes = np.nan_to_num(fluxes, nan=0.0, posinf=1.0e30, neginf=-1.0e30)
    errors = np.nan_to_num(errors, nan=1.0e30, posinf=1.0e30, neginf=1.0e30)
    errors = np.clip(np.abs(errors), 1.0e-30, 1.0e30)

    spectra = cfg.spectroscopy_list
    spec_instruments = tuple(
        str(spectrum.instrument) if spectrum.instrument is not None else f"spectrum_{i}"
        for i, spectrum in enumerate(spectra)
    )
    spec_resolving_power = np.asarray(
        [
            float(spectrum.resolving_power)
            if spectrum.resolving_power is not None
            else np.nan
            for spectrum in spectra
        ],
        dtype=float,
    )
    spec_aperture_diameter_arcsec = np.asarray(
        [
            float(spectrum.aperture_diameter_arcsec)
            if spectrum.aperture_diameter_arcsec is not None
            else np.nan
            for spectrum in spectra
        ],
        dtype=float,
    )
    spec_psf_fwhm_arcsec = np.asarray(
        [
            float(spectrum.psf_fwhm_arcsec)
            if spectrum.psf_fwhm_arcsec is not None
            else np.nan
            for spectrum in spectra
        ],
        dtype=float,
    )
    spec_psf_effective_radius_arcsec = np.sqrt(2.0) * spec_psf_fwhm_arcsec / 2.354820045
    spec_effective_spatial_scale_arcsec = np.where(
        np.isfinite(spec_aperture_diameter_arcsec) & (spec_aperture_diameter_arcsec > 0.0),
        0.5 * spec_aperture_diameter_arcsec,
        spec_psf_effective_radius_arcsec,
    )
    spec_host_capture_table, spec_agn_capture_fraction = spectral_aperture_capture_tables(
        spec_aperture_diameter_arcsec,
        spec_psf_fwhm_arcsec,
        [str(spectrum.flux_calibration).lower() for spectrum in spectra],
    )
    if spectra:
        spec_wave_chunks = []
        spec_flux_chunks = []
        spec_error_chunks = []
        spec_mask_chunks = []
        spec_index_chunks = []
        spec_padding_chunks = []
        if spec_pad_to is not None and len(spec_pad_to) != len(spectra):
            raise ValueError("spec_pad_to needs one pixel count per spectrum.")
        for i, spectrum in enumerate(spectra):
            wave = np.asarray(spectrum.wave_obs, dtype=float)
            flux = np.asarray(spectrum.fluxes, dtype=float)
            err = np.asarray(spectrum.errors, dtype=float)
            mask = usable_spectral_pixels(spectrum)
            valid_wave = np.isfinite(wave) & (wave > 0.0)
            # Keep explicitly masked finite pixels for a regular model grid,
            # but never let an invalid wavelength enter JAX model arithmetic:
            # a masked NaN can still create a NaN reverse-mode derivative via
            # ``0 * NaN``. Invalid wavelengths sort last and receive harmless,
            # monotonically increasing placeholders while remaining masked.
            order = np.argsort(np.where(valid_wave, wave, np.inf))
            wave_sorted = np.asarray(wave[order], dtype=float).copy()
            valid_wave_sorted = valid_wave[order]
            if not np.all(valid_wave_sorted):
                valid_values = wave_sorted[valid_wave_sorted]
                fill_base = float(valid_values[-1]) if valid_values.size else 1.0
                n_invalid = int(np.count_nonzero(~valid_wave_sorted))
                wave_sorted[~valid_wave_sorted] = fill_base * (
                    1.0 + 1.0e-8 * np.arange(1, n_invalid + 1, dtype=float)
                )
            flux_sorted, err_sorted, mask_sorted = flux[order], err[order], mask[order]
            n_pad = 0 if spec_pad_to is None else int(spec_pad_to[i]) - wave.size
            if n_pad < 0:
                raise ValueError(f"Spectrum {i} has {wave.size} pixels, more than spec_pad_to={spec_pad_to[i]}.")
            if n_pad:
                ln_good = np.log(wave_sorted[valid_wave_sorted])
                step = float(np.median(np.diff(ln_good))) if ln_good.size > 1 else 1.0e-4
                wave_sorted = np.concatenate([wave_sorted, wave_sorted[-1] * np.exp(step * np.arange(1, n_pad + 1))])
                flux_sorted = np.concatenate([flux_sorted, np.zeros(n_pad)])
                err_sorted = np.concatenate([err_sorted, np.full(n_pad, np.inf)])
                mask_sorted = np.concatenate([mask_sorted, np.zeros(n_pad, dtype=bool)])
            spec_wave_chunks.append(wave_sorted)
            spec_flux_chunks.append(flux_sorted)
            spec_error_chunks.append(err_sorted)
            spec_mask_chunks.append(mask_sorted)
            spec_index_chunks.append(np.full(wave.size + n_pad, i, dtype=int))
            spec_padding_chunks.append(np.arange(wave.size + n_pad) >= wave.size)
        spec_wave_obs = np.concatenate(spec_wave_chunks)
        spec_fluxes = np.concatenate(spec_flux_chunks)
        spec_errors = np.concatenate(spec_error_chunks)
        spec_mask = np.concatenate(spec_mask_chunks)
        spec_spectrum_index = np.concatenate(spec_index_chunks)
        spec_padding = np.concatenate(spec_padding_chunks)
        spec_fluxes = np.nan_to_num(spec_fluxes, nan=0.0, posinf=1.0e30, neginf=-1.0e30)
        spec_errors = np.nan_to_num(spec_errors, nan=1.0e30, posinf=1.0e30, neginf=1.0e30)
        spec_errors = np.clip(np.abs(spec_errors), 1.0e-30, 1.0e30)
    else:
        spec_wave_obs = np.array([], dtype=float)
        spec_fluxes = np.array([], dtype=float)
        spec_errors = np.array([], dtype=float)
        spec_mask = np.array([], dtype=bool)
        spec_spectrum_index = np.array([], dtype=int)
        spec_padding = np.array([], dtype=bool)
        spec_effective_spatial_scale_arcsec = np.array([], dtype=float)
        spec_aperture_diameter_arcsec = np.array([], dtype=float)
        spec_host_capture_table = np.zeros((0, SPEC_CAPTURE_LOG_R_GRID.size), dtype=float)
        spec_agn_capture_fraction = np.array([], dtype=float)
        spec_instruments = ()
        spec_resolving_power = np.array([], dtype=float)

    rest_wave = np.geomspace(cfg.galaxy.rest_wave_min, cfg.galaxy.rest_wave_max, cfg.galaxy.n_wave).astype(float)
    obs_wave = rest_wave * (1.0 + max(cfg.observation.redshift, 0.0))
    cosmology = FlatLambdaCDM(H0=cfg.galaxy.cosmology_h0, Om0=cfg.galaxy.cosmology_om0)
    t_obs_gyr = float(cosmology.age(max(cfg.observation.redshift, 0.0)).value)
    luminosity_distance_m = float(cosmology.luminosity_distance(max(cfg.observation.redshift, 0.0)).to_value(u.m))
    gal_t_table = np.geomspace(
        max(cfg.galaxy.sfh_t_min_gyr, 1e-3),
        max(t_obs_gyr, cfg.galaxy.sfh_t_min_gyr * 1.01),
        int(cfg.galaxy.sfh_n_steps),
    ).astype(float)
    if cfg.galaxy.fit_host:
        ssp_data = load_cached_ssp_data(cfg.galaxy.dsps_ssp_fn)
        host_basis = _build_host_basis(rest_wave, ssp_data, cfg.galaxy.ssp_imf)
        host_basis_jax = _build_host_basis_jax(ssp_data, host_basis, gal_t_table)
    else:
        ssp_data = _empty_ssp_data()
        host_basis = _empty_host_basis(rest_wave)
        host_basis_jax = _empty_host_basis_jax(rest_wave, gal_t_table)

    spec_rest_wave = np.array([], dtype=float)
    spec_host_basis_jax = None
    needs_spec_host_basis = bool(
        cfg.galaxy.fit_host
        and bool(cfg.spectroscopy_list)
        and spec_wave_obs.size > 0
        and not cfg.observation.fits_redshift
    )
    if needs_spec_host_basis:
        spec_rest_wave = (spec_wave_obs / (1.0 + max(cfg.observation.redshift, 0.0))).astype(float)
        spec_host_basis = _build_host_basis(spec_rest_wave, ssp_data, cfg.galaxy.ssp_imf)
        spec_host_basis_jax = _build_host_basis_jax(ssp_data, spec_host_basis, gal_t_table)

    filter_responses = _load_filter_responses(cfg)
    loaded_filters = [_prepare_loaded_filter(obs_wave, response) for response in filter_responses]
    packed_filters = _pack_loaded_filters(loaded_filters)
    packed_filters_jax = _pack_loaded_filters_jax(packed_filters)
    packed_filter_curves_jax = _pack_filter_curves_jax(loaded_filters)
    igm_cache_jax = _build_igm_cache_jax(rest_wave)
    templates = _load_templates(cfg)
    nebular_templates_jax = _load_nebular_templates_jax(bool(cfg.galaxy.fit_host and cfg.nebular.enabled))
    nebular_rest_templates_jax = _build_nebular_rest_templates_jax(rest_wave, cfg, nebular_templates_jax)
    (
        feii_template_on_rest,
        dust_lumin_rest,
        dl07_single_u_rest,
        dl07_powerlaw_rest,
    ) = _build_rest_template_cache(rest_wave, templates)
    fixed_nebular_line_profile = _build_fixed_nebular_line_profile(rest_wave, cfg, nebular_templates_jax)
    rest_wave_jax = jnp.asarray(rest_wave, dtype=jnp.float64)
    obs_wave_jax = jnp.asarray(obs_wave, dtype=jnp.float64)
    filter_effective_wavelength_jax = jnp.asarray(np.array([f.effective_wavelength for f in loaded_filters], dtype=float), dtype=jnp.float64)
    dust_alpha_grid_jax = jnp.asarray(templates.dust_alpha_grid, dtype=jnp.float64)
    feii_template_on_rest_jax = jnp.asarray(feii_template_on_rest, dtype=jnp.float64)
    dust_lumin_rest_jax = jnp.asarray(dust_lumin_rest, dtype=jnp.float64)
    dl07_umin_grid_jax = jnp.asarray(templates.dl07_umin_grid, dtype=jnp.float64)
    dl07_qpah_grid_jax = jnp.asarray(templates.dl07_qpah_grid, dtype=jnp.float64)
    dl07_single_u_rest_jax = jnp.asarray(dl07_single_u_rest, dtype=jnp.float64)
    dl07_powerlaw_rest_jax = jnp.asarray(dl07_powerlaw_rest, dtype=jnp.float64)
    fixed_nebular_line_profile_jax = (
        None
        if fixed_nebular_line_profile is None
        else jnp.asarray(fixed_nebular_line_profile, dtype=jnp.float64)
    )
    if cfg.observation.fits_redshift:
        fixed_redshift_jax = None
        fixed_luminosity_distance_m_jax = None
        fixed_igm_jax = None
        fixed_filter_projection_jax = None
        fixed_scalar_filter_projection_jax = None
        fixed_local_line_projection_cache_jax = None
        fixed_local_nebular_line_projection_cache_jax = None
        redshift_projection_cache_jax = _build_redshift_projection_cache_jax(
            rest_wave,
            packed_filters,
            igm_cache_jax,
            cfg,
            cosmology,
        )
        igm_redshift_table_jax = _build_igm_redshift_table_jax(igm_cache_jax, cfg)
    else:
        fixed_redshift_jax = jnp.asarray(float(cfg.observation.redshift), dtype=jnp.float64)
        fixed_luminosity_distance_m_jax = jnp.asarray(luminosity_distance_m, dtype=jnp.float64)
        igm_redshift_table_jax = None
        fixed_igm_jax = _build_fixed_igm_jax(igm_cache_jax, float(cfg.observation.redshift))
        filter_projection, scalar_projection = _build_fixed_filter_projection_matrices(
            rest_wave,
            packed_filters,
            np.asarray(fixed_igm_jax, dtype=float),
            luminosity_distance_m,
            float(cfg.observation.redshift),
        )
        fixed_filter_projection_jax = jnp.asarray(filter_projection, dtype=jnp.float64)
        fixed_scalar_filter_projection_jax = jnp.asarray(scalar_projection, dtype=jnp.float64)
        fixed_local_line_projection_cache_jax = _build_fixed_local_line_projection_cache_jax(
            cfg,
            templates,
            loaded_filters,
            float(cfg.observation.redshift),
            luminosity_distance_m,
            np.asarray(fixed_igm_jax, dtype=float),
        )
        fixed_local_nebular_line_projection_cache_jax = _build_fixed_local_nebular_line_projection_cache_jax(
            cfg,
            nebular_templates_jax,
            loaded_filters,
            float(cfg.observation.redshift),
            luminosity_distance_m,
            np.asarray(fixed_igm_jax, dtype=float),
        )
        redshift_projection_cache_jax = None

    mw_ebv = 0.0
    contrast_mw_transmission = 1.0
    if cfg.observation.apply_mw_deredden and cfg.observation.ra is not None and cfg.observation.dec is not None:
        coord = SkyCoord(cfg.observation.ra * u.deg, cfg.observation.dec * u.deg)
        mw_ebv = float(_get_sfd_query()(coord))
        factors = np.array(
            [_mw_band_attenuation_factor(f.work_wave, f.transmission, mw_ebv) for f in loaded_filters],
            dtype=float,
        )
        if photometry.aperture_contrast is not None:
            index = list(photometry.filter_names).index(photometry.aperture_contrast.filter_name)
            contrast_mw_transmission = float(factors[index])
        fluxes = fluxes / np.clip(factors, 1e-12, None)
        errors = errors / np.clip(factors, 1e-12, None)
        if spec_wave_obs.size > 0:
            spec_factors = _mw_pixel_attenuation_factor(spec_wave_obs, mw_ebv)
            spec_fluxes = spec_fluxes / np.clip(spec_factors, 1e-12, None)
            spec_errors = spec_errors / np.clip(spec_factors, 1e-12, None)

    spectral_prior_config = _build_spectral_prior_config(cfg, spec_fluxes, spec_mask)
    spec_line_amp_groups = np.zeros((3, 0))
    if spectral_prior_config is not None and cfg.agn.line_activation_rest is not None:
        spectral_prior_config, spec_line_amp_groups = _fix_line_table_amplitudes(cfg, spectral_prior_config)
    spec_coverage = None
    if not cfg.observation.fits_redshift:
        spec_coverage = spectral_coverage_rest(
            spec_wave_obs, spec_mask, cfg.observation.redshift, cfg.agn.line_coverage_margin_kms
        )

    if np.size(spec_wave_obs):
        line_coverage_grid, line_coverage_fraction = spectral_line_coverage_table(
            spec_wave_obs, spec_mask, spec_spectrum_index, spec_padding, n_spectra=len(spec_instruments)
        )
    else:
        line_coverage_grid = np.array([0.0, 1.0])
        line_coverage_fraction = np.zeros((2, LINE_COVERAGE_GRID_SIZE))
    return ModelContext(
        fit_config=cfg,
        rest_wave=rest_wave,
        obs_wave=obs_wave,
        ssp_data=ssp_data,
        host_basis=host_basis,
        host_basis_jax=host_basis_jax,
        spec_host_basis_jax=spec_host_basis_jax,
        spec_rest_wave_jax=jnp.asarray(spec_rest_wave, dtype=jnp.float64),
        t_obs_gyr=t_obs_gyr,
        luminosity_distance_m=luminosity_distance_m,
        gal_t_table=gal_t_table,
        filters=loaded_filters,
        packed_filters=packed_filters,
        packed_filters_jax=packed_filters_jax,
        packed_filter_curves_jax=packed_filter_curves_jax,
        igm_cache_jax=igm_cache_jax,
        templates=templates,
        nebular_templates_jax=nebular_templates_jax,
        nebular_rest_templates_jax=nebular_rest_templates_jax,
        rest_wave_jax=rest_wave_jax,
        obs_wave_jax=obs_wave_jax,
        filter_effective_wavelength_jax=filter_effective_wavelength_jax,
        feii_template_on_rest_jax=feii_template_on_rest_jax,
        dust_alpha_grid_jax=dust_alpha_grid_jax,
        dust_lumin_rest_jax=dust_lumin_rest_jax,
        dl07_umin_grid_jax=dl07_umin_grid_jax,
        dl07_qpah_grid_jax=dl07_qpah_grid_jax,
        dl07_single_u_rest_jax=dl07_single_u_rest_jax,
        dl07_powerlaw_rest_jax=dl07_powerlaw_rest_jax,
        fixed_nebular_line_profile_jax=fixed_nebular_line_profile_jax,
        fixed_redshift_jax=fixed_redshift_jax,
        fixed_luminosity_distance_m_jax=fixed_luminosity_distance_m_jax,
        fixed_igm_jax=fixed_igm_jax,
        fixed_filter_projection_jax=fixed_filter_projection_jax,
        fixed_scalar_filter_projection_jax=fixed_scalar_filter_projection_jax,
        fixed_local_line_projection_cache_jax=fixed_local_line_projection_cache_jax,
        fixed_local_nebular_line_projection_cache_jax=fixed_local_nebular_line_projection_cache_jax,
        redshift_projection_cache_jax=redshift_projection_cache_jax,
        fluxes=fluxes,
        errors=errors,
        upper_limits=upper_limits,
        data_mask=data_mask,
        positive_detected_mask=positive_detected_mask,
        effective_spatial_scale_arcsec=np.asarray(effective_spatial_scale_arcsec, dtype=float),
        photometry_total_capture=np.asarray(photometry_total_capture, dtype=bool),
        photometry_psf_scale=np.asarray(photometry_psf_scale & ~photometry_total_capture, dtype=bool),
        spec_wave_obs=np.asarray(spec_wave_obs, dtype=float),
        spec_fluxes=np.asarray(spec_fluxes, dtype=float),
        spec_errors=np.asarray(spec_errors, dtype=float),
        spec_mask=np.asarray(spec_mask, dtype=bool),
        spec_spectrum_index=np.asarray(spec_spectrum_index, dtype=int),
        spec_effective_spatial_scale_arcsec=np.asarray(spec_effective_spatial_scale_arcsec, dtype=float),
        spec_aperture_diameter_arcsec=np.asarray(spec_aperture_diameter_arcsec, dtype=float),
        spec_host_capture_table=np.asarray(spec_host_capture_table, dtype=float),
        spec_agn_capture_fraction=np.asarray(spec_agn_capture_fraction, dtype=float),
        spec_instruments=spec_instruments,
        spec_resolving_power=spec_resolving_power,
        spectral_prior_config=spectral_prior_config,
        mw_ebv=mw_ebv,
        aperture_contrast=photometry.aperture_contrast,
        contrast_mw_transmission=contrast_mw_transmission,
        igm_redshift_table_jax=igm_redshift_table_jax,
        spec_has_data=bool(spec_wave_obs.size > 0 and np.any(spec_mask)),
        spec_line_coverage_rest=np.asarray(spec_coverage if spec_coverage is not None else (np.nan, np.nan), dtype=float),
        spec_padding=np.asarray(spec_padding, dtype=bool),
        spec_line_coverage_grid=line_coverage_grid,
        spec_line_coverage_fraction=line_coverage_fraction,
        spec_line_amp_groups=spec_line_amp_groups,
    )
