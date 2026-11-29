"""Build the static :class:`ModelContext` before a fit.

Loads and packs the filters, AGN and nebular templates and the DSPS SSP basis,
precomputes the redshift and IGM caches, and converts the data and configuration
into the JAX arrays the model reads during inference.
"""

from __future__ import annotations

# This module loads vendored resources and model assets used by jaxsedfit.
# Some of those bundled resources originate from GRAHSP/pcigale template and
# filter data distributed under the CeCILL v2 license.
# See LICENSES/CeCILL-v2.txt, LICENSES/THIRD_PARTY_NOTICES.md, and the README
# files in src/jaxsedfit/resources/ for provenance details.

import hashlib
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.cosmology import FlatLambdaCDM
from astropy import units as u
from dustmaps.sfd import SFDQuery
import extinction

from .config import (
    FEII_DESI_NMF_BASIS_NAME,
    FEII_TEMPLATE_NAME,
    EmissionLineTemplate,
    FeIITemplate,
    FilterCurve,
    FitConfig,
    PhotometryData,
    _check_feii_template_name,
    validate_feii_basis,
)
from .filters import (
    _package_resource_path,
    filter_effective_wavelength,
    load_filter_curve,
    normalize_filter_curve,
    resolve_filter_name,
    vendored_filter_registry,
)


@dataclass
class LoadedFilter:
    """One prepared filter response on the model evaluation grid."""
    name: str
    wave: np.ndarray
    native_transmission: np.ndarray
    transmission: np.ndarray
    effective_wavelength: float
    interp_indices: np.ndarray
    interp_weight: np.ndarray
    work_wave: np.ndarray


@dataclass
class PackedFilters:
    """Padded filter interpolation metadata for vectorized photometry projection."""
    interp_indices: np.ndarray
    interp_weight: np.ndarray
    transmission: np.ndarray
    work_wave: np.ndarray
    effective_wavelength: np.ndarray
    valid_mask: np.ndarray


@dataclass
class PackedFiltersJax:
    """JAX-native packed filter arrays reused by the photometry projection path."""
    interp_indices: jnp.ndarray
    interp_weight: jnp.ndarray
    transmission: jnp.ndarray
    work_wave: jnp.ndarray
    effective_wavelength: jnp.ndarray
    valid_mask: jnp.ndarray


@dataclass
class PackedFilterCurvesJax:
    """JAX-native raw filter curves for local component quadrature.

    The ``uniform_*`` arrays resample each curve onto its own uniform wavelength grid
    (per-filter start ``uniform_wave0`` and step ``uniform_dwave``), so a lookup is index arithmetic instead of a binary
    search over the native samples. ``None`` falls back to interpolating the native curves.
    """
    wave: jnp.ndarray
    transmission: jnp.ndarray
    denom: jnp.ndarray
    valid_mask: jnp.ndarray
    uniform_wave0: jnp.ndarray | None = None
    uniform_dwave: jnp.ndarray | None = None
    uniform_last_index: jnp.ndarray | None = None
    uniform_transmission: jnp.ndarray | None = None


@dataclass
class IGMCacheJax:
    """Cached wavelength-only arrays used by the IGM transmission model."""
    wavelength: jnp.ndarray
    z_n: jnp.ndarray
    z_n2: jnp.ndarray
    z_eval: jnp.ndarray
    z_n9: jnp.ndarray
    z_l: jnp.ndarray
    wl_ratio: jnp.ndarray
    fact: jnp.ndarray
    fact_eval: jnp.ndarray
    n_eval: jnp.ndarray
    val_gt9_coeff: jnp.ndarray
    term2: jnp.ndarray
    coeff: jnp.ndarray


@dataclass
class LoadedTemplates:
    """Template arrays required by the supported AGN and host-dust components."""
    feii_wave: np.ndarray
    feii_lumin: np.ndarray
    line_wave: np.ndarray
    line_blagn: np.ndarray
    line_sy2: np.ndarray
    line_liner: np.ndarray
    dust_alpha_grid: np.ndarray
    dust_wave: np.ndarray
    dust_lumin: np.ndarray
    dl07_umin_grid: np.ndarray
    dl07_qpah_grid: np.ndarray
    dl07_single_u: np.ndarray
    dl07_powerlaw: np.ndarray
    # K-component Fe II basis on ``feii_wave``, shape (K, n), scaled so that
    # ``feii_lumin`` is the basis summed at ``feii_mean_weights``. None for a
    # single Fe II template (the default composite or inline ``lumin``).
    feii_basis: np.ndarray | None = None
    feii_mean_weights: np.ndarray | None = None


@dataclass
class NebularTemplatesJax:
    """JAX-native CIGALE nebular line and continuum template grids."""
    z_grid: jnp.ndarray
    logu_grid: jnp.ndarray
    ne_grid: jnp.ndarray
    line_wave_a: jnp.ndarray
    line_lumin_per_photon: jnp.ndarray
    continuum_wave_a: jnp.ndarray
    continuum_lumin_per_a_per_photon: jnp.ndarray


@dataclass
class NebularRestTemplatesJax:
    """Nebular templates already interpolated or broadened onto rest_wave."""
    line_profile_per_photon: jnp.ndarray | None
    continuum_lumin_per_a_per_photon: jnp.ndarray


@dataclass
class RedshiftProjectionCacheJax:
    """Photometric projection matrices tabulated over redshift."""
    redshift_grid: jnp.ndarray
    filter_projection: jnp.ndarray
    scalar_projection: jnp.ndarray


@dataclass
class FixedLocalLineProjectionCacheJax:
    """Fixed-z local AGN line projection terms tabulated over line width."""
    log_width_grid: jnp.ndarray
    profile_norm: jnp.ndarray
    attenuation_curve: jnp.ndarray
    projection_weight: jnp.ndarray
    rest_line_wave: jnp.ndarray


@dataclass
class FixedLocalNebularLineProjectionCacheJax:
    """Fixed-z local nebular line projection terms tabulated over line width."""
    log_width_grid: jnp.ndarray
    profile_norm: jnp.ndarray
    attenuation_curve: jnp.ndarray
    projection_weight: jnp.ndarray
    rest_line_wave: jnp.ndarray


@dataclass
class SSPData:
    """Raw DSPS SSP grids cached for repeated host-model construction.

    ``ssp_surviving_mstar`` is the optional surviving stellar mass (living stars
    plus remnants) per formed solar mass, shape ``(n_met, n_age)``, read from an
    ``ssp_surviving_mstar`` dataset in the SSP file. When the file has no such
    dataset, the host model uses the DSPS fitting function for the declared IMF.
    """
    ssp_lgmet: np.ndarray
    ssp_lg_age_gyr: np.ndarray
    ssp_wave: np.ndarray
    ssp_flux: np.ndarray
    ssp_surviving_mstar: np.ndarray | None = None


@dataclass
class HostBasis:
    """Precomputed SSP basis arrays on the model rest-wavelength grid.

    ``surviving_frac_by_age`` has shape (n_age,) for the DSPS IMF calibration or
    (n_met, n_age) when the SSP file supplies its own surviving-mass table.
    """
    rest_llambda: np.ndarray
    surviving_frac_by_age: np.ndarray
    n_ly_per_msun: np.ndarray
    ly_lum_per_msun: np.ndarray


@dataclass
class HostBasisJax:
    """JAX-native host-basis arrays reused by the Diffstar host model.

    The SSP spectra are ``rest_llambda * rest_llambda_scale`` in W/Angstrom per
    Msun. jaxsedfit stores ``rest_llambda`` in float32 divided by its maximum
    (so values lie in [0, 1]) with the float64 ``rest_llambda_scale``, which
    halves the memory traffic of the SSP contractions without any float32
    range limit. Bases built elsewhere may keep float64 and a scale of 1.
    """
    ssp_lgmet: jnp.ndarray
    ssp_lg_age_gyr: jnp.ndarray
    rest_llambda: jnp.ndarray
    surviving_frac_by_age: jnp.ndarray
    n_ly_per_msun: jnp.ndarray
    ly_lum_per_msun: jnp.ndarray
    gal_t_table: jnp.ndarray
    rest_llambda_scale: Any = 1.0


def _empty_ssp_data() -> SSPData:
    """Return a minimal SSP payload for contexts without a host component."""

    return SSPData(
        ssp_lgmet=np.asarray([0.0], dtype=float),
        ssp_lg_age_gyr=np.asarray([0.0], dtype=float),
        ssp_wave=np.asarray([1.0], dtype=float),
        ssp_flux=np.zeros((1, 1, 1), dtype=float),
    )


def _empty_host_basis(rest_wave: np.ndarray) -> HostBasis:
    """Return a zero host basis for AGN-only contexts.

    Parameters
    ----------
    rest_wave : numpy.ndarray
        Rest-frame model wavelength grid in Angstrom, shape (n_wave,).
    """

    return HostBasis(
        rest_llambda=np.zeros((1, 1, rest_wave.size), dtype=float),
        surviving_frac_by_age=np.ones(1, dtype=float),
        n_ly_per_msun=np.zeros((1, 1), dtype=float),
        ly_lum_per_msun=np.zeros((1, 1), dtype=float),
    )


def _empty_host_basis_jax(rest_wave: np.ndarray, gal_t_table: np.ndarray) -> HostBasisJax:
    """Return a zero JAX host basis for AGN-only contexts.

    Parameters
    ----------
    rest_wave : numpy.ndarray
        Rest-frame model wavelength grid in Angstrom, shape (n_wave,).
    gal_t_table : numpy.ndarray
        Cosmic-time grid for SFH evaluation in Gyr, shape (n_t,).
    """

    host_basis = _empty_host_basis(rest_wave)
    return HostBasisJax(
        ssp_lgmet=jnp.asarray([0.0], dtype=jnp.float64),
        ssp_lg_age_gyr=jnp.asarray([0.0], dtype=jnp.float64),
        rest_llambda=jnp.asarray(host_basis.rest_llambda, dtype=jnp.float64),
        surviving_frac_by_age=jnp.asarray(host_basis.surviving_frac_by_age, dtype=jnp.float64),
        n_ly_per_msun=jnp.asarray(host_basis.n_ly_per_msun, dtype=jnp.float64),
        ly_lum_per_msun=jnp.asarray(host_basis.ly_lum_per_msun, dtype=jnp.float64),
        gal_t_table=jnp.asarray(gal_t_table, dtype=jnp.float64),
    )


@dataclass
class IGMRedshiftTableJax:
    """IGM transmission tabulated on a uniform redshift grid, for rest wavelengths it affects."""
    z0: jnp.ndarray
    dz: jnp.ndarray
    columns: np.ndarray
    table: jnp.ndarray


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


_SFD_QUERY_CACHE: dict[str, Any] = {}
_SSP_DATA_CACHE: dict[str, SSPData] = {}
_FILTER_RESPONSE_CACHE: dict[tuple[Any, ...], list[Any]] = {}
_TEMPLATE_CACHE: dict[tuple[Any, ...], LoadedTemplates] = {}
# Rest-frame band of the classical optical Fe II blend (R_FeII band).
FEII_OPTICAL_BAND_A = (4434.0, 4684.0)
# Mean template value over FEII_OPTICAL_BAND_A (linear interpolation between
# pixels). This is the value of the previous default template (Bruhweiler &
# Verner 2008, unit value at 4575 A), so an Fe II amplitude still sets the
# same mean optical Fe II f_lambda over that band and the amplitude priors
# keep their meaning.
FEII_OPTICAL_BAND_MEAN = 0.274125
_FEII_OPTICAL_PIECE_RANGE_A = (3686.0, 7484.0)
_VENDORED_FEII_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}
_VENDORED_FEII_BASIS_CACHE: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
_DALE2014_CACHE: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
# Keyed by the rest-frame grid, which differs for every spectrum (about 35 MB per
# entry), so only the most recently used grids are kept (dicts keep insertion order).
_HOST_BASIS_CACHE: dict[tuple[Any, ...], HostBasis] = {}
_HOST_BASIS_CACHE_SIZE = 8
_REST_TEMPLATE_CACHE: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]] = {}
_NEBULAR_TEMPLATE_CACHE: dict[str, NebularTemplatesJax] = {}
_NEBULAR_REST_TEMPLATE_CACHE: dict[tuple[Any, ...], tuple[np.ndarray | None, np.ndarray]] = {}
_FIXED_NEBULAR_LINE_PROFILE_CACHE: dict[tuple[Any, ...], np.ndarray] = {}
_REDSHIFT_PROJECTION_CACHE: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
_FIXED_LOCAL_LINE_PROJECTION_CACHE: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
_FIXED_LOCAL_NEBULAR_LINE_PROJECTION_CACHE: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
_FILTER_MAX_OUTSIDE_FRACTION = 0.01
C_KMS = 299792.458


# ln host capture scale (arcsec) grid of ``ModelContext.spec_host_capture_table``.
SPEC_CAPTURE_LOG_R_GRID = np.linspace(np.log(1.0e-3), np.log(1.0e3), 241)


def _seeing_aperture_capture(host_scale_arcsec, aperture_radius_arcsec, psf_fwhm_arcsec, n_quad=256):
    """Fraction of the host light inside a circular aperture after Gaussian seeing.

    The host has the profile of the capture law, Sigma ~ (1 + (r/R)^2)^-2, whose
    enclosed fraction is r^2 / (r^2 + R^2). A point at radius r blurred by a
    Gaussian of width sigma lands inside radius a with probability
    ncx2.cdf(a^2/sigma^2, 2, r^2/sigma^2), and this is integrated over the
    profile with Gauss-Legendre quadrature in u = r^2 / (r^2 + R^2).

    Parameters
    ----------
    host_scale_arcsec : array_like
        Host capture scales R (arcsec).
    aperture_radius_arcsec, psf_fwhm_arcsec : float
        Aperture radius and seeing FWHM (arcsec).
    """
    from scipy.stats import ncx2

    sigma = float(psf_fwhm_arcsec) / 2.354820045
    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    u = 0.5 * (nodes + 1.0)
    w = 0.5 * weights
    host = np.asarray(host_scale_arcsec, dtype=float)[:, None]
    r2 = host**2 * u / (1.0 - u)
    p_in = ncx2.cdf((float(aperture_radius_arcsec) / sigma) ** 2, 2, r2 / sigma**2)
    return np.sum(w * p_in, axis=1)


def spectral_aperture_capture_tables(aperture_diameter_arcsec, psf_fwhm_arcsec, flux_calibration):
    """Host capture tables and AGN capture fractions of each spectrum.

    Parameters
    ----------
    aperture_diameter_arcsec, psf_fwhm_arcsec : array_like
        Per-spectrum aperture diameter and seeing FWHM (arcsec, NaN if unknown).
    flux_calibration : sequence of str
        Per-spectrum ``SpectroscopyData.flux_calibration``.

    Returns
    -------
    host_table : numpy.ndarray
        Host capture fraction on ``SPEC_CAPTURE_LOG_R_GRID``, shape
        (n_spectra, n_grid). With both the aperture and the seeing, the exact
        seeing-blurred capture, divided by the point-source capture for
        point-source calibrated spectra. With only one, the capture law with that
        radius (the aperture radius, or sqrt(2) sigma of the PSF). With neither, 1.
    agn_capture : numpy.ndarray
        Point-source capture fraction, below 1 only for ``"aperture"`` calibrated
        spectra with both the aperture and the seeing.
    """
    aperture = np.asarray(aperture_diameter_arcsec, dtype=float)
    fwhm = np.asarray(psf_fwhm_arcsec, dtype=float)
    host_scale = np.exp(SPEC_CAPTURE_LOG_R_GRID)
    host_table = np.ones((aperture.size, host_scale.size), dtype=float)
    agn_capture = np.ones(aperture.size, dtype=float)
    for i in range(aperture.size):
        has_aperture = bool(np.isfinite(aperture[i]) and aperture[i] > 0.0)
        has_psf = bool(np.isfinite(fwhm[i]) and fwhm[i] > 0.0)
        if has_aperture and has_psf:
            radius = 0.5 * aperture[i]
            sigma = fwhm[i] / 2.354820045
            point = 1.0 - np.exp(-(radius**2) / (2.0 * sigma**2))
            host = _seeing_aperture_capture(host_scale, radius, fwhm[i])
            if str(flux_calibration[i]).lower() == "aperture":
                host_table[i] = host
                agn_capture[i] = point
            else:
                host_table[i] = np.clip(host / point, 0.0, 1.0)
        elif has_aperture or has_psf:
            radius = 0.5 * aperture[i] if has_aperture else np.sqrt(2.0) * fwhm[i] / 2.354820045
            host_table[i] = radius**2 / (radius**2 + host_scale**2)
    return host_table, agn_capture


# Nominal line widths (FWHM, km/s) of the broad and narrow families that decide
# whether a line is covered by the spectrum (model.DEFAULT_*_LINE_WIDTH_KMS).
LINE_COVERAGE_FWHM_KMS = (3000.0, 500.0)
# Points of the per-object coverage table in observed log wavelength.
LINE_COVERAGE_GRID_SIZE = 8192
# A pixel spacing more than this many times the spacing on the other side is a gap.
GAP_SPACING_RATIO = 1.5


def spectral_pixel_intervals(wave, mask, spectrum_index, padding=None):
    """Observed-frame wavelength interval [lo, hi] of every valid spectral pixel.

    Each pixel extends half-way to its neighbours in the same spectrum, so
    neighbouring pixels tile the range without holes. It does not extend past
    the first or last pixel of a spectrum, nor into a gap in the wavelength grid
    (a spacing more than ``GAP_SPACING_RATIO`` times the spacing on the other
    side, e.g. a detector gap or pixels removed from the data). Masked, padded
    and non-finite pixels get an empty interval.

    Parameters
    ----------
    wave : array_like
        Observed wavelengths in Angstrom, shape (n_pixels,).
    mask : array_like
        True for valid pixels.
    spectrum_index : array_like
        Spectrum of each pixel.
    padding : array_like, optional
        True for padding pixels.

    Returns
    -------
    lo, hi : numpy.ndarray
        Interval edges in Angstrom.
    """
    wave = np.asarray(wave, dtype=float)
    index = np.asarray(spectrum_index)
    valid = np.asarray(mask, dtype=bool) & np.isfinite(wave) & (wave > 0.0)
    if padding is not None and np.size(padding) == wave.size:
        valid &= ~np.asarray(padding, dtype=bool)
    n = wave.size
    gap_left = np.full(n, np.inf)
    gap_right = np.full(n, np.inf)
    if n > 1:
        d = np.diff(wave)
        same = (index[1:] == index[:-1]) & (d > 0.0)
        gap_left[1:] = np.where(same, d, np.inf)
        gap_right[:-1] = np.where(same, d, np.inf)
    with np.errstate(invalid="ignore"):
        extend_left = np.isfinite(gap_left) & (~np.isfinite(gap_right) | (gap_left <= GAP_SPACING_RATIO * gap_right))
        extend_right = np.isfinite(gap_right) & (~np.isfinite(gap_left) | (gap_right <= GAP_SPACING_RATIO * gap_left))
    # Neither spectrum ends nor pixels next to a gap extend outward; an end
    # pixel has no finite spacing on its outer side, so extend_* is False there.
    left = np.where(extend_left, 0.5 * np.where(np.isfinite(gap_left), gap_left, 0.0), 0.0)
    right = np.where(extend_right, 0.5 * np.where(np.isfinite(gap_right), gap_right, 0.0), 0.0)
    left = np.where(valid, left, 0.0)
    right = np.where(valid, right, 0.0)
    return wave - left, wave + right


def spectral_line_coverage_table(wave, mask, spectrum_index, padding=None, n_spectra=1):
    """Fraction of a broad and of a narrow line profile that falls on valid pixels.

    The fraction depends only on the observed wavelength (the profile widths are
    fixed velocities), so it is tabulated once per object on a log-wavelength
    grid and interpolated in the model. With several spectra the largest
    fraction among them counts (repeated spectra of one range are not added).

    Returns
    -------
    grid : numpy.ndarray
        ``(log_start, log_step)`` of the grid in ln(Angstrom).
    fraction : numpy.ndarray
        Shape (2, LINE_COVERAGE_GRID_SIZE): broad, then narrow.
    """
    from scipy.special import ndtr

    wave = np.asarray(wave, dtype=float)
    index = np.asarray(spectrum_index)
    lo, hi = spectral_pixel_intervals(wave, mask, index, padding)
    occupied = hi > lo
    fraction = np.zeros((2, LINE_COVERAGE_GRID_SIZE))
    if not np.any(occupied):
        return np.array([0.0, 1.0]), fraction
    pad = 8.0 * max(LINE_COVERAGE_FWHM_KMS) / 299792.458
    log_lo = float(np.log(lo[occupied].min())) - pad
    log_hi = float(np.log(hi[occupied].max())) + pad
    step = (log_hi - log_lo) / (LINE_COVERAGE_GRID_SIZE - 1)
    centre = np.exp(log_lo + step * np.arange(LINE_COVERAGE_GRID_SIZE))
    for k in range(max(int(n_spectra), 1)):
        sel = occupied & (index == k)
        if not np.any(sel):
            continue
        # Merge touching pixel intervals into runs: the profile integral over a
        # run is the difference of two normal CDFs.
        order = np.argsort(lo[sel])
        run_lo, run_hi = lo[sel][order], hi[sel][order]
        starts = np.r_[True, run_lo[1:] > run_hi[:-1] * (1.0 + 1.0e-12)]
        runs_lo = run_lo[starts]
        runs_hi = np.maximum.reduceat(run_hi, np.flatnonzero(starts))
        for f, fwhm in enumerate(LINE_COVERAGE_FWHM_KMS):
            sigma = centre * (fwhm / 299792.458) / 2.354820045
            frac = (ndtr((runs_hi[None, :] - centre[:, None]) / sigma[:, None])
                    - ndtr((runs_lo[None, :] - centre[:, None]) / sigma[:, None])).sum(axis=1)
            fraction[f] = np.maximum(fraction[f], np.clip(frac, 0.0, 1.0))
    return np.array([log_lo, step]), fraction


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


def _array_content_key(values: Any) -> tuple[str, str] | None:
    """Return a content hash for cache keys; ``id()`` is unsafe because ids are reused.

    Parameters
    ----------
    values : object
        Array-like, optionally an astropy Quantity, or None.
    """
    if values is None:
        return None
    unit = str(getattr(values, "unit", ""))
    raw = np.ascontiguousarray(np.asarray(getattr(values, "value", values), dtype=float))
    digest = hashlib.sha1(raw.tobytes())
    digest.update(str(raw.shape).encode())
    return unit, digest.hexdigest()


def _load_ssp_templates(dsps_ssp_fn: str):
    """Load DSPS SSP templates from the configured HDF5 file.

    Parameters
    ----------
    dsps_ssp_fn : str
        Path to the DSPS SSP template HDF5 file.
    """
    from dsps import load_ssp_templates

    return load_ssp_templates(fn=dsps_ssp_fn)


def _get_sfd_query():
    """Return a cached dustmaps SFDQuery instance."""
    cache_key = "default"
    if cache_key not in _SFD_QUERY_CACHE:
        _SFD_QUERY_CACHE[cache_key] = SFDQuery()
    return _SFD_QUERY_CACHE[cache_key]


def _as_angstrom_values(values) -> np.ndarray:
    """Convert wavelength-like values to a float Angstrom array.


    Parameters
    ----------
    values : array_like or astropy.units.Quantity
        Wavelengths; plain numbers are assumed to already be Angstrom.
    """
    if hasattr(values, "to_value"):
        return np.asarray(values.to_value(u.AA), dtype=float)
    return np.asarray(values, dtype=float)


def _scalar_angstrom_value(value) -> float:
    """Convert one wavelength-like scalar to Angstrom units.

    Parameters
    ----------
    value : float or astropy.units.Quantity
        Wavelength; a plain number is assumed to already be Angstrom.
    """
    if hasattr(value, "to_value"):
        return float(value.to_value(u.AA))
    return float(value)


def _inline_wavelengths_to_angstrom(values, wavelength_unit: str | None, label: str) -> np.ndarray:
    """Convert explicitly unit-tagged inline template wavelengths to Angstrom."""
    aliases = {
        "angstrom": u.AA,
        "angstroms": u.AA,
        "aa": u.AA,
        "a": u.AA,
        "nm": u.nm,
        "nanometer": u.nm,
        "nanometers": u.nm,
        "um": u.um,
        "micron": u.um,
        "microns": u.um,
    }
    unit_key = str(wavelength_unit).strip().lower()
    try:
        unit = aliases[unit_key]
    except KeyError as exc:
        raise ValueError(f"{label}.wavelength_unit must be one of: angstrom, nm, micron.") from exc
    return np.asarray((np.asarray(values, dtype=float) * unit).to_value(u.AA), dtype=float)


def _mw_band_attenuation_factor(wave_obs, filt_trans, ebv, r_v=3.1):
    """Compute the Milky Way attenuation factor integrated through one bandpass.

    Parameters
    ----------
    wave_obs : numpy.ndarray
        Observed-frame wavelengths of the band samples in Angstrom.
    filt_trans : numpy.ndarray
        Filter transmission at ``wave_obs`` (negative values clipped).
    ebv : float
        Milky Way E(B-V) in magnitudes (e.g. from SFD).
    r_v : float
        Total-to-selective extinction ratio for the Fitzpatrick (1999) law.
    """
    wave_obs = np.asarray(wave_obs, dtype=float)
    filt_trans = np.clip(np.asarray(filt_trans, dtype=float), 0.0, None)
    if (not np.isfinite(ebv)) or ebv == 0.0:
        return 1.0
    a_lambda = extinction.fitzpatrick99(wave_obs, a_v=float(r_v) * float(ebv), r_v=float(r_v))
    attenuation = 10.0 ** (-0.4 * np.asarray(a_lambda, dtype=float))
    inv_wave = 1.0 / np.clip(wave_obs, 1e-8, None)
    denom = float(np.trapezoid(filt_trans * inv_wave, wave_obs))
    numer = float(np.trapezoid(filt_trans * attenuation * inv_wave, wave_obs))
    if denom <= 0.0 or numer <= 0.0:
        return 1.0
    return numer / denom


def _mw_pixel_attenuation_factor(wave_obs, ebv, r_v=3.1):
    """Compute the Milky Way attenuation factor at observed-frame wavelengths.

    Parameters
    ----------
    wave_obs : numpy.ndarray
        Observed-frame wavelengths in Angstrom (e.g. spectral pixels).
    ebv : float
        Milky Way E(B-V) in magnitudes.
    r_v : float
        Total-to-selective extinction ratio for the Fitzpatrick (1999) law.
    """
    wave_obs = np.asarray(wave_obs, dtype=float)
    factors = np.ones_like(wave_obs, dtype=float)
    if (not np.isfinite(ebv)) or ebv == 0.0 or wave_obs.size == 0:
        return factors
    valid = np.isfinite(wave_obs) & (wave_obs > 0.0)
    if not np.any(valid):
        return factors
    a_lambda = extinction.fitzpatrick99(wave_obs[valid], a_v=float(r_v) * float(ebv), r_v=float(r_v))
    factors[valid] = 10.0 ** (-0.4 * np.asarray(a_lambda, dtype=float))
    return factors


def _load_optional_ssp_surviving_mstar(dsps_ssp_fn: str) -> np.ndarray | None:
    """Read the optional ``ssp_surviving_mstar`` dataset of an SSP HDF5 file.

    Returns None when the file is not readable as HDF5 or has no such dataset,
    so the public DSPS files keep the IMF-based surviving-mass calibration.

    Parameters
    ----------
    dsps_ssp_fn : str
        Path to the SSP template HDF5 file.
    """
    import h5py

    path = Path(dsps_ssp_fn).expanduser()
    if not path.is_file():
        return None
    try:
        with h5py.File(path, "r") as handle:
            if "ssp_surviving_mstar" not in handle:
                return None
            return np.asarray(handle["ssp_surviving_mstar"], dtype=float)
    except OSError:
        return None


def load_cached_ssp_data(dsps_ssp_fn: str) -> SSPData:
    """Load DSPS SSP data once and cache it by input file path.

    Parameters
    ----------
    dsps_ssp_fn : str
        Path to the DSPS SSP template HDF5 file; the resolved path is the cache key.
    """
    cache_key = str(Path(dsps_ssp_fn).expanduser().resolve())
    cached = _SSP_DATA_CACHE.get(cache_key)
    if cached is not None:
        return cached
    ssp_data = _load_ssp_templates(dsps_ssp_fn)
    surviving = getattr(ssp_data, "ssp_surviving_mstar", None)
    if surviving is None:
        surviving = _load_optional_ssp_surviving_mstar(dsps_ssp_fn)
    loaded = SSPData(
        ssp_lgmet=np.asarray(ssp_data.ssp_lgmet, dtype=float),
        ssp_lg_age_gyr=np.asarray(ssp_data.ssp_lg_age_gyr, dtype=float),
        ssp_wave=np.asarray(ssp_data.ssp_wave, dtype=float),
        ssp_flux=np.asarray(ssp_data.ssp_flux, dtype=float),
        ssp_surviving_mstar=None if surviving is None else np.asarray(surviving, dtype=float),
    )
    _SSP_DATA_CACHE[cache_key] = loaded
    return loaded


def _filter_response_cache_key(cfg: FitConfig) -> tuple[Any, ...]:
    """Build a stable cache key for resolved filter responses.

    Parameters
    ----------
    cfg : FitConfig
        Validated fit configuration.
    """
    return (
        tuple(str(name) for name in cfg.photometry.filter_names) if cfg.photometry is not None else (),
        tuple(
            (
                curve.name,
                _array_content_key(curve.wave),
                _array_content_key(curve.transmission),
                curve.effective_wavelength,
            )
            for curve in cfg.filters.curves
        ),
    )


def _load_filter_responses(cfg: FitConfig):
    """Resolve configured filters to internal filter curves, using caching.

    Parameters
    ----------
    cfg : FitConfig
        Fit configuration providing photometry filter names and inline filter curves.
    """
    cache_key = _filter_response_cache_key(cfg)
    cached = _FILTER_RESPONSE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    inline_curves = {curve.name: curve for curve in cfg.filters.curves}
    responses = []
    filter_names = () if cfg.photometry is None else cfg.photometry.filter_names
    for filter_name in filter_names:
        if filter_name in inline_curves:
            responses.append(normalize_filter_curve(inline_curves[filter_name], name=filter_name))
            continue
        resolved_name = resolve_filter_name(filter_name)
        if resolved_name in vendored_filter_registry():
            responses.append(load_filter_curve(filter_name))
            continue
        raise ValueError(
            f"Filter {filter_name!r} was not provided inline and is not available in vendored jaxsedfit filters."
        )
    _FILTER_RESPONSE_CACHE[cache_key] = responses
    return responses


def _build_spectral_prior_config(cfg: FitConfig, spec_fluxes: np.ndarray, spec_mask: np.ndarray) -> Mapping[str, Any] | None:
    """Build standard data-scale priors for joint spectral fitting.

    Parameters
    ----------
    cfg : FitConfig
        Fit configuration; uses ``cfg.agn`` smart-prior options and ``cfg.observation.redshift``.
    spec_fluxes : numpy.ndarray
        Concatenated observed spectral fluxes in mJy, shape (n_pix,).
    spec_mask : numpy.ndarray
        Boolean mask of usable spectral pixels, shape (n_pix,).
    """
    spectral_cfg = cfg.agn
    if not bool(spectral_cfg.use_smart_line_priors):
        return None
    from .spectroscopy import build_spectral_prior_config

    flux = np.asarray(spec_fluxes, dtype=float)
    mask = np.asarray(spec_mask, dtype=bool)
    valid = mask & np.isfinite(flux)
    flux_for_priors = flux[valid]
    if flux_for_priors.size == 0:
        flux_for_priors = np.asarray([max(float(spectral_cfg.line_flux_scale_mjy), 1.0e-8)], dtype=float)
    flux_rest = flux_for_priors * (1.0 + float(cfg.observation.redshift))
    prior_config = build_spectral_prior_config(
        flux_rest,
        include_elg_narrow_lines=bool(spectral_cfg.include_elg_narrow_lines),
        include_high_ionization_lines=bool(spectral_cfg.include_high_ionization_lines),
    )
    if hasattr(prior_config, "to_mapping"):
        prior_config = prior_config.to_mapping()
    else:
        prior_config = dict(prior_config)
    # Use stable NUTS geometry: amplitudes and active width
    # coordinates live on standardized prior coordinates before block-dense
    # mass adaptation.
    prior_config["standardize_active_priors"] = True
    return prior_config


def _fix_line_table_amplitudes(cfg: FitConfig, prior_config: Mapping[str, Any]):
    """Move data-scaled amplitude bounds out of a fixed tied-line table.

    With ``agn.line_activation_rest`` the line table is shared by objects of
    different flux levels (:func:`jaxsedfit.fit_batch`), so its structure must not
    depend on the data. The data-scaled ``inisca``/``minsca``/``maxsca`` of each row
    become per-group arrays for the context, and the table keeps placeholders.

    Returns
    -------
    prior_config : dict
        Copy of ``prior_config`` with placeholder amplitudes in the line table.
    amp_groups : numpy.ndarray
        (init, min, max) amplitude of each tied-line flux group, shape (3, n_groups).
    """
    from .spectroscopy import SpectralComponentConfig, build_joint_tied_line_meta

    agn = cfg.agn
    table = (prior_config.get("line") or {}).get("table")
    if not (agn.fit_lines and agn.tied_lines and agn.line_table is None and isinstance(table, list)):
        return prior_config, np.zeros((3, 0))
    meta = build_joint_tied_line_meta(
        SpectralComponentConfig(
            line_prior_config=prior_config,
            line_coverage_rest=tuple(agn.line_activation_rest),
            include_elg_narrow_lines=bool(agn.include_elg_narrow_lines),
            include_high_ionization_lines=bool(agn.include_high_ionization_lines),
        )
    )
    if meta is None:
        return prior_config, np.zeros((3, 0))
    amp_groups = np.stack([np.asarray(meta[k], dtype=float) for k in ("amp_init_group", "amp_min_group", "amp_max_group")])
    prior_config = dict(prior_config)
    prior_config["line"] = {
        **prior_config["line"],
        "table": [{**row, "inisca": 0.01, "minsca": 1.0e-4, "maxsca": 1.0} for row in table],
    }
    return prior_config, amp_groups


def _load_templates(cfg: FitConfig) -> LoadedTemplates:
    """Load AGN and host-dust template arrays required by the current config.

    Parameters
    ----------
    cfg : FitConfig
        Fit configuration selecting AGN templates and the host-dust model.
    """
    need_agn_templates = bool(cfg.agn.fit_agn or cfg.spectroscopy_list)
    need_dust_templates = bool(cfg.galaxy.fit_host and cfg.galaxy.use_energy_balance)
    # Keep lightweight/legacy config-like objects compatible with the
    # pre-DL07 API. Full FitConfig instances always provide these fields.
    dust_model = str(getattr(cfg.galaxy, "dust_model", "dale2014")).lower()
    dust_umin = float(getattr(cfg.galaxy, "dust_umin", 1.0))
    feii = cfg.agn.feii_template
    em = cfg.agn.emission_line_template
    cache_key = (
        need_agn_templates,
        need_dust_templates,
        dust_model,
        feii.name,
        feii.wavelength_unit,
        em.wavelength_unit,
        _array_content_key(feii.wave),
        _array_content_key(feii.lumin),
        _array_content_key(feii.basis),
        _array_content_key(feii.mean_weights),
        _array_content_key(em.wave),
        _array_content_key(em.lumin_blagn),
        _array_content_key(em.lumin_sy2),
        _array_content_key(em.lumin_liner),
    )
    cached = _TEMPLATE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    dl07_umin_grid = np.asarray([dust_umin], dtype=float)
    dl07_qpah_grid = np.asarray([2.5], dtype=float)
    dl07_single_u = np.zeros((1, 1, 1), dtype=float)
    dl07_powerlaw = np.zeros((1, 1, 1), dtype=float)
    if need_dust_templates and dust_model == "dale2014":
        dust_alpha_grid, dust_wave, dust_lumin = _load_vendored_dale2014_templates()
        dl07_single_u = np.zeros((1, 1, dust_wave.size), dtype=float)
        dl07_powerlaw = np.zeros((1, 1, dust_wave.size), dtype=float)
    elif need_dust_templates:
        (
            dl07_umin_grid,
            dl07_qpah_grid,
            dust_wave,
            dl07_single_u,
            dl07_powerlaw,
        ) = _load_vendored_dl07_templates()
        dust_alpha_grid = np.asarray([float(cfg.galaxy.dust_alpha)], dtype=float)
        dust_lumin = np.zeros((1, dust_wave.size), dtype=float)
    else:
        dust_alpha_grid = np.asarray([float(cfg.galaxy.dust_alpha)], dtype=float)
        dust_wave = np.asarray([1.0], dtype=float)
        dust_lumin = np.zeros((1, 1), dtype=float)
    if not need_agn_templates:
        loaded = LoadedTemplates(
            feii_wave=np.asarray([1.0], dtype=float),
            feii_lumin=np.asarray([0.0], dtype=float),
            line_wave=np.asarray([1.0], dtype=float),
            line_blagn=np.asarray([0.0], dtype=float),
            line_sy2=np.asarray([0.0], dtype=float),
            line_liner=np.asarray([0.0], dtype=float),
            dust_alpha_grid=dust_alpha_grid,
            dust_wave=dust_wave,
            dust_lumin=dust_lumin,
            dl07_umin_grid=dl07_umin_grid,
            dl07_qpah_grid=dl07_qpah_grid,
            dl07_single_u=dl07_single_u,
            dl07_powerlaw=dl07_powerlaw,
        )
        _TEMPLATE_CACHE[cache_key] = loaded
        return loaded
    # Resolve the Fe II and emission-line templates independently, so an inline
    # template for one is never silently replaced by the vendored default.
    feii_basis = None
    feii_mean_weights = None
    if feii.wave is not None and feii.basis is not None:
        feii_wave = _inline_wavelengths_to_angstrom(feii.wave, feii.wavelength_unit, "agn.feii_template")
        feii_wave, feii_basis, feii_mean_weights = _normalize_feii_basis(feii_wave, feii.basis, feii.mean_weights)
        feii_lumin = feii_mean_weights @ feii_basis
    elif feii.wave is not None:
        warn_single_feii_template("an inline single Fe II template (agn.feii_template.lumin)")
        feii_wave = _inline_wavelengths_to_angstrom(feii.wave, feii.wavelength_unit, "agn.feii_template")
        feii_lumin = np.asarray(feii.lumin, dtype=float)
    elif str(feii.name) == FEII_DESI_NMF_BASIS_NAME:
        feii_wave, feii_basis, feii_mean_weights = _load_vendored_feii_basis(feii.name)
        feii_lumin = feii_mean_weights @ feii_basis
    else:
        _check_feii_template_name(feii.name)
        warn_single_feii_template(f"the composite Fe II template (agn.feii_template.name={feii.name!r})")
        feii_wave, feii_lumin = _load_vendored_feii_template()
    if em.wave is not None:
        line_wave = _inline_wavelengths_to_angstrom(em.wave, em.wavelength_unit, "agn.emission_line_template")
        line_blagn = np.asarray(em.lumin_blagn, dtype=float)
        line_sy2 = np.asarray(em.lumin_sy2, dtype=float)
        line_liner = np.asarray(em.lumin_liner, dtype=float)
    else:
        line_path = _package_resource_path("resources/templates/emission_line_table.formatted")
        line_data = np.loadtxt(
            line_path,
            comments="#",
            dtype=[
                ("name", "U32"),
                ("wave", "f8"),
                ("broad", "f8"),
                ("S2", "f8"),
                ("LINER", "f8"),
            ],
        )
        line_wave = np.asarray(line_data["wave"], dtype=float)
        line_blagn = np.asarray(line_data["broad"], dtype=float)
        line_sy2 = np.asarray(line_data["S2"], dtype=float)
        line_liner = np.asarray(line_data["LINER"], dtype=float)
    loaded = LoadedTemplates(
        feii_wave=np.asarray(feii_wave, dtype=float),
        feii_lumin=feii_lumin,
        line_wave=line_wave,
        line_blagn=line_blagn,
        line_sy2=line_sy2,
        line_liner=line_liner,
        dust_alpha_grid=dust_alpha_grid,
        dust_wave=dust_wave,
        dust_lumin=dust_lumin,
        dl07_umin_grid=dl07_umin_grid,
        dl07_qpah_grid=dl07_qpah_grid,
        dl07_single_u=dl07_single_u,
        dl07_powerlaw=dl07_powerlaw,
        feii_basis=feii_basis,
        feii_mean_weights=feii_mean_weights,
    )
    _TEMPLATE_CACHE[cache_key] = loaded
    return loaded


def _feii_band_mean(wave: np.ndarray, flux: np.ndarray) -> float:
    """Mean of an Fe II spectrum over FEII_OPTICAL_BAND_A (linear interpolation).

    Parameters
    ----------
    wave : numpy.ndarray
        Rest-frame wavelengths in Angstrom (increasing).
    flux : numpy.ndarray
        Fe II f_lambda on ``wave``.
    """
    lo, hi = FEII_OPTICAL_BAND_A
    band = np.union1d(wave[(wave > lo) & (wave < hi)], [lo, hi])
    return float(np.trapezoid(np.interp(band, wave, flux), band) / (hi - lo))


def _normalize_feii_basis(
    wave, basis, mean_weights=None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate a K-component Fe II basis and scale it like the composite.

    All basis spectra are multiplied by one common factor so that the basis
    summed at the mean weights (normalized to sum to one) has the mean
    FEII_OPTICAL_BAND_MEAN over FEII_OPTICAL_BAND_A. ``feii_norm`` then keeps
    its optical meaning at the reference shape, as for the composite.

    Parameters
    ----------
    wave : array_like
        Rest-frame vacuum wavelengths in Angstrom, shape (n,), increasing.
    basis : array_like
        Nonnegative f_lambda basis spectra, shape (K, n).
    mean_weights : array_like or None
        Positive reference weights, shape (K,); None gives equal weights.

    Returns
    -------
    tuple of numpy.ndarray
        Wavelengths (n,), scaled basis (K, n) and mean weights summing to one (K,).
    """
    wave, basis, mean_weights = validate_feii_basis(wave, basis, mean_weights)
    band_mean = _feii_band_mean(wave, mean_weights @ basis)
    if not np.isfinite(band_mean) or band_mean <= 0.0:
        lo, hi = FEII_OPTICAL_BAND_A
        raise ValueError(
            f"The Fe II basis at its mean weights has no flux over {lo:g}-{hi:g} A, "
            "so it cannot be normalized like the built-in template."
        )
    return wave, basis * (FEII_OPTICAL_BAND_MEAN / band_mean), mean_weights


def _load_vendored_feii_basis(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load a built-in K-component Fe II basis from its vendored npz file.

    ``feii_<name>.npz`` holds ``wave`` (rest-frame vacuum Angstrom, increasing),
    ``basis`` (K, n), ``mean_weights`` (K,) and provenance strings. The basis
    is scaled by :func:`_normalize_feii_basis`.

    Parameters
    ----------
    name : str
        Built-in basis name, for example ``"desi_nmf"``.

    Returns
    -------
    tuple of numpy.ndarray
        Wavelengths (n,), scaled basis (K, n) and mean weights summing to one (K,).
    """
    cache_key = f"feii-basis::{name}"
    cached = _VENDORED_FEII_BASIS_CACHE.get(cache_key)
    if cached is None:
        path = _package_resource_path(f"resources/templates/feii_{name}.npz")
        with np.load(path, allow_pickle=False) as data:
            cached = _normalize_feii_basis(data["wave"], data["basis"], data["mean_weights"])
        _VENDORED_FEII_BASIS_CACHE[cache_key] = cached
    return tuple(array.copy() for array in cached)


def warn_single_feii_template(what: str) -> None:
    """Emit the deprecation warning for a single-template Fe II model.

    Parameters
    ----------
    what : str
        Description of the template in use, for the message.
    """
    warnings.warn(
        f"Fitting Fe II with {what} is deprecated and will be removed. Use the DESI Fe II basis "
        f"(agn.feii_template = FeIITemplate(name={FEII_DESI_NMF_BASIS_NAME!r})), a K-component basis learned from "
        "a Kurucz line model of DESI quasar spectra, with a fitted shape. It will become the default.",
        DeprecationWarning,
        stacklevel=3,
    )


def _load_vendored_feii_template() -> tuple[np.ndarray, np.ndarray]:
    """Load the built-in Fe II template: the jaxqsofit UV + optical composite.

    ``fe_uv.txt`` (Vestergaard & Wilkes 2001 below 2200 A, Salviander et al.
    2007 at 2200-3090 A, Tsuzuki et al. 2006 at 3090-3500 A) and
    ``fe_optical.txt`` (Boroson & Green 1992) are unchanged copies of the
    jaxqsofit / PyQSOFit files: log10 rest wavelength [A] and f_lambda
    [erg/s/cm2/A], both I Zw 1 Fe II spectra. As in jaxqsofit, negative values
    are clipped and the optical piece is kept at 3686-7484 A (air); its air
    wavelengths are then converted to vacuum, about +84 km/s. Unlike
    jaxqsofit, which rescales each piece to its own 99th percentile, the two
    pieces keep their native relative flux scale: the mean f_lambda over
    2200-3090 A is 2.21 times the mean over 4434-4684 A, and the integrated
    Fe II flux ratio in the Tsuzuki et al. (2006) bands, U1 (2200-2660 A) over
    O1 (4400-4700 A), is 4.0 (Tsuzuki et al. measure 1.6 for I Zw 1 without
    and 3.0 with an intrinsic-extinction correction). The two pieces are
    joined on one grid (UV pixels, pixels at the UV spacing across the
    3500-3686 A gap, optical pixels). The files have no Fe II in that gap;
    there the template is a straight line in f_lambda from the last UV pixel
    to the first optical pixel. The UV/optical split at
    FEII_UV_OPTICAL_SPLIT_A (3600 A) falls in the gap. Both pieces are then
    multiplied by one common factor so the template's mean over
    FEII_OPTICAL_BAND_A is FEII_OPTICAL_BAND_MEAN, so the amplitude keeps its
    optical meaning.

    Returns
    -------
    tuple of numpy.ndarray
        Rest-frame wavelength [A] (increasing) and the relative f_lambda
        template.
    """
    cache_key = "feii::jaxqsofit"
    cached = _VENDORED_FEII_CACHE.get(cache_key)
    if cached is not None:
        return cached[0].copy(), cached[1].copy()

    uv = np.loadtxt(_package_resource_path("resources/templates/fe_uv.txt"))
    op = np.loadtxt(_package_resource_path("resources/templates/fe_optical.txt"))
    uv_log_wave = np.asarray(uv[:, 0], dtype=float)
    uv_wave, uv_flux = 10.0**uv_log_wave, np.maximum(np.asarray(uv[:, 1], dtype=float), 0.0)
    op_wave = 10.0 ** np.asarray(op[:, 0], dtype=float)
    op_flux = np.maximum(np.asarray(op[:, 1], dtype=float), 0.0)
    keep = (op_wave > _FEII_OPTICAL_PIECE_RANGE_A[0]) & (op_wave < _FEII_OPTICAL_PIECE_RANGE_A[1])
    op_wave, op_flux = op_wave[keep], op_flux[keep]
    # Boroson & Green (1992) wavelengths are in air; the UV piece, the line
    # table and SDSS spectra are in vacuum. Air to vacuum (Morton 2000).
    sigma2 = (1.0e4 / op_wave) ** 2
    op_wave = op_wave * (1.0 + 8.34254e-5 + 2.406147e-2 / (130.0 - sigma2) + 1.5998e-4 / (38.9 - sigma2))
    step = float(np.median(np.diff(uv_log_wave)))
    n_gap = int(np.floor((np.log10(op_wave[0]) - uv_log_wave[-1]) / step))
    gap_wave = 10.0 ** (uv_log_wave[-1] + step * np.arange(1, n_gap + 1))
    gap_wave = gap_wave[gap_wave < op_wave[0]]
    wave = np.concatenate([uv_wave, gap_wave, op_wave])
    # The files leave 3500-3686 A empty. Fill it with a straight line in
    # f_lambda from the last UV pixel to the first optical pixel: no features
    # are invented and the template stays continuous.
    gap_flux = np.interp(gap_wave, [uv_wave[-1], op_wave[0]], [uv_flux[-1], op_flux[0]])
    flux = np.concatenate([uv_flux, gap_flux, op_flux])
    lo, hi = FEII_OPTICAL_BAND_A
    band = np.union1d(wave[(wave > lo) & (wave < hi)], [lo, hi])
    band_mean = float(np.trapezoid(np.interp(band, wave, flux), band) / (hi - lo))
    flux = flux * (FEII_OPTICAL_BAND_MEAN / band_mean)
    _VENDORED_FEII_CACHE[cache_key] = (wave, flux)
    return wave.copy(), flux.copy()


def _load_vendored_dale2014_templates() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load and normalize the vendored Dale 2014 host-dust template grid."""
    cache_key = "dale2014-host"
    cached = _DALE2014_CACHE.get(cache_key)
    if cached is not None:
        return cached
    base = _package_resource_path("resources/templates/dale2014")
    alpha_grid = np.asarray(np.genfromtxt(base / "dhcal.dat")[:, 1], dtype=float)
    raw_templates = np.asarray(np.genfromtxt(base / "spectra.0.00AGN.dat"), dtype=float)
    wave_nm = np.asarray(raw_templates[:, 0] * 1.0e3, dtype=float)
    stell = np.asarray(np.genfromtxt(base / "stellar_SED_age13Gyr_tau10Gyr.spec"), dtype=float)
    wave_stell_nm = np.asarray(stell[:, 0] * 0.1, dtype=float)
    stell_emission_nm = np.asarray(stell[:, 1] * 10.0, dtype=float)
    stell_interp_nm = np.interp(wave_nm, wave_stell_nm, stell_emission_nm)
    dust_lumin_nm = []
    for idx in range(alpha_grid.size):
        lumin_with_stell_nm = np.power(10.0, raw_templates[:, idx + 1]) / np.clip(wave_nm, 1.0e-30, None)
        constant = lumin_with_stell_nm[7] / max(stell_interp_nm[7], 1.0e-30)
        lumin_nm = lumin_with_stell_nm - stell_interp_nm * constant
        lumin_nm = np.clip(lumin_nm, 0.0, None)
        lumin_nm[wave_nm < 2.0e3] = 0.0
        norm = float(np.trapezoid(lumin_nm, x=wave_nm))
        dust_lumin_nm.append(lumin_nm / (norm if np.isfinite(norm) and norm > 0.0 else 1.0e-30))
    dust_lumin_nm = np.asarray(dust_lumin_nm, dtype=float)
    wave_ang = wave_nm * 10.0
    dust_lumin_ang = dust_lumin_nm / 10.0
    loaded = (alpha_grid, wave_ang, dust_lumin_ang)
    _DALE2014_CACHE[cache_key] = loaded
    return loaded


def _load_vendored_dl07_templates() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Load the vendored DL07 grid with fixed ``U_max=1e6`` and alpha=2."""
    import h5py

    path = _package_resource_path("resources/templates/dl07_templates.h5")
    with h5py.File(path, "r") as handle:
        return (
            np.asarray(handle["umin_grid"][:], dtype=float),
            np.asarray(handle["qpah_grid"][:], dtype=float),
            np.asarray(handle["wavelength"][:], dtype=float),
            np.asarray(handle["single_u"][:], dtype=float),
            np.asarray(handle["powerlaw"][:], dtype=float),
        )


def _prepare_loaded_filter(obs_wave: np.ndarray, response: FilterCurve) -> LoadedFilter:
    """Precompute interpolation metadata for one filter on the model grid.

    Parameters
    ----------
    obs_wave : numpy.ndarray
        Observed-frame model wavelength grid in Angstrom, ascending, shape (n_wave,).
    response : FilterCurve
        Filter curve with wavelengths in Angstrom (or a Quantity).
    """
    filt_wave = _as_angstrom_values(response.wave)
    trans = np.clip(np.asarray(response.transmission, dtype=float), 0.0, None)
    effective = (
        filter_effective_wavelength(filt_wave, trans)
        if response.effective_wavelength is None
        else _scalar_angstrom_value(response.effective_wavelength)
    )
    # Reject bands whose response falls materially outside the model grid; projecting them
    # would otherwise extrapolate the SED linearly from the last two grid points.
    total_response = float(np.trapezoid(trans, filt_wave))
    inside = (filt_wave >= obs_wave[0]) & (filt_wave <= obs_wave[-1])
    outside_response = total_response - float(np.trapezoid(np.where(inside, trans, 0.0), filt_wave))
    if total_response <= 0.0 or outside_response > _FILTER_MAX_OUTSIDE_FRACTION * total_response:
        raise ValueError(
            f"Filter {response.name!r} ({filt_wave[0]:.4g}-{filt_wave[-1]:.4g} A) is not covered by the "
            f"observed-frame model grid ({obs_wave[0]:.4g}-{obs_wave[-1]:.4g} A); adjust "
            "galaxy.rest_wave_min/rest_wave_max or drop the band."
        )
    mask = (obs_wave >= filt_wave[0]) & (obs_wave <= filt_wave[-1])
    work_wave = obs_wave[mask]
    if work_wave.size < 2:
        lo = max(filt_wave[0], obs_wave[0])
        hi = min(filt_wave[-1], obs_wave[-1])
        work_wave = np.linspace(lo, hi, min(max(obs_wave.size // 4, 16), 512))
    trans_r = np.interp(work_wave, filt_wave, trans, left=0.0, right=0.0)
    interp_indices = np.searchsorted(obs_wave, work_wave) - 1
    interp_indices = np.clip(interp_indices, 0, obs_wave.size - 2)
    denom = obs_wave[interp_indices + 1] - obs_wave[interp_indices]
    interp_weight = np.clip((work_wave - obs_wave[interp_indices]) / np.clip(denom, 1e-12, None), 0.0, 1.0)
    return LoadedFilter(
        name=response.name,
        wave=filt_wave,
        native_transmission=trans.astype(float),
        transmission=trans_r,
        effective_wavelength=effective,
        interp_indices=interp_indices.astype(int),
        interp_weight=interp_weight.astype(float),
        work_wave=work_wave.astype(float),
    )


def _lnu_lsun_per_hz_to_llambda_w_per_a_np(wave_a: np.ndarray, lnu_lsun_per_hz: np.ndarray) -> np.ndarray:
    """Convert DSPS `Lnu` in Lsun/Hz to `Llambda` in W/Angstrom using NumPy.

    Parameters
    ----------
    wave_a : numpy.ndarray
        Wavelengths in Angstrom, broadcastable against ``lnu_lsun_per_hz``.
    lnu_lsun_per_hz : numpy.ndarray
        Specific luminosity L_nu in Lsun/Hz (per Msun for DSPS SSPs).
    """
    wave_m = np.maximum(np.asarray(wave_a, dtype=float), 1e-12) * 1.0e-10
    lnu_w_per_hz = np.asarray(lnu_lsun_per_hz, dtype=float) * 3.828e26
    return lnu_w_per_hz * 2.99792458e8 / (wave_m * wave_m) * 1.0e-10


def _ssp_lyman_basis_np(ssp_wave: np.ndarray, ssp_llambda_w_per_a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Integrate SSP Lyman-continuum photon rates and luminosities per solar mass.

    Parameters
    ----------
    ssp_wave : numpy.ndarray
        SSP rest-frame wavelength grid in Angstrom, shape (n_ssp_wave,).
    ssp_llambda_w_per_a : numpy.ndarray
        SSP L_lambda in W/Angstrom per Msun, shape (n_met, n_age, n_ssp_wave).
    """
    wave = np.asarray(ssp_wave, dtype=float)
    mask = wave < 912.0
    nmet, nage = ssp_llambda_w_per_a.shape[:2]
    if np.count_nonzero(mask) < 2:
        return np.zeros((nmet, nage), dtype=float), np.zeros((nmet, nage), dtype=float)
    wave_ly = wave[mask]
    llambda_ly = np.clip(np.asarray(ssp_llambda_w_per_a[:, :, mask], dtype=float), 0.0, None)
    h_j_s = 6.62607015e-34
    c_m_s = 2.99792458e8
    photon_kernel = wave_ly[None, None, :] * 1.0e-10 / (h_j_s * c_m_s)
    n_ly = np.trapezoid(llambda_ly * photon_kernel, x=wave_ly, axis=-1)
    ly_lum = np.trapezoid(llambda_ly, x=wave_ly, axis=-1)
    return np.nan_to_num(n_ly, nan=0.0, posinf=0.0, neginf=0.0), np.nan_to_num(ly_lum, nan=0.0, posinf=0.0, neginf=0.0)


def _pack_loaded_filters(filters: Sequence[LoadedFilter]) -> PackedFilters:
    """Pack per-filter interpolation arrays into padded matrices.

    Parameters
    ----------
    filters : Sequence[LoadedFilter]
        Prepared filters to pad into (n_filters, max_points) arrays.
    """
    if not filters:
        return PackedFilters(
            interp_indices=np.zeros((0, 1), dtype=int),
            interp_weight=np.zeros((0, 1), dtype=float),
            transmission=np.zeros((0, 1), dtype=float),
            work_wave=np.zeros((0, 1), dtype=float),
            effective_wavelength=np.zeros(0, dtype=float),
            valid_mask=np.zeros((0, 1), dtype=bool),
        )
    n_filters = len(filters)
    max_points = max(f.work_wave.size for f in filters)
    interp_indices = np.zeros((n_filters, max_points), dtype=int)
    interp_weight = np.zeros((n_filters, max_points), dtype=float)
    transmission = np.zeros((n_filters, max_points), dtype=float)
    work_wave = np.zeros((n_filters, max_points), dtype=float)
    valid_mask = np.zeros((n_filters, max_points), dtype=bool)
    effective_wavelength = np.zeros(n_filters, dtype=float)
    for i, filt in enumerate(filters):
        n = filt.work_wave.size
        interp_indices[i, :n] = filt.interp_indices
        interp_weight[i, :n] = filt.interp_weight
        transmission[i, :n] = filt.transmission
        work_wave[i, :n] = filt.work_wave
        valid_mask[i, :n] = True
        effective_wavelength[i] = filt.effective_wavelength
        if n < max_points:
            interp_indices[i, n:] = filt.interp_indices[-1]
            interp_weight[i, n:] = filt.interp_weight[-1]
            transmission[i, n:] = 0.0
            work_wave[i, n:] = filt.work_wave[-1]
    return PackedFilters(
        interp_indices=interp_indices,
        interp_weight=interp_weight,
        transmission=transmission,
        work_wave=work_wave,
        effective_wavelength=effective_wavelength,
        valid_mask=valid_mask,
    )


def _pack_loaded_filters_jax(packed_filters: PackedFilters) -> PackedFiltersJax:
    """Convert packed filter arrays into JAX arrays once per model context.

    Parameters
    ----------
    packed_filters : PackedFilters
        NumPy packed filter arrays to convert.
    """
    return PackedFiltersJax(
        interp_indices=jnp.asarray(packed_filters.interp_indices, dtype=jnp.int32),
        interp_weight=jnp.asarray(packed_filters.interp_weight, dtype=jnp.float64),
        transmission=jnp.asarray(packed_filters.transmission, dtype=jnp.float64),
        work_wave=jnp.asarray(packed_filters.work_wave, dtype=jnp.float64),
        effective_wavelength=jnp.asarray(packed_filters.effective_wavelength, dtype=jnp.float64),
        valid_mask=jnp.asarray(packed_filters.valid_mask, dtype=bool),
    )


def _pack_filter_curves_jax(filters: Sequence[LoadedFilter]) -> PackedFilterCurvesJax:
    """Pack native filter curves for direct local-grid quadrature.

    Parameters
    ----------
    filters : Sequence[LoadedFilter]
        Prepared filters whose native curves are packed.
    """
    if not filters:
        return PackedFilterCurvesJax(
            wave=jnp.zeros((0, 1), dtype=jnp.float64),
            transmission=jnp.zeros((0, 1), dtype=jnp.float64),
            valid_mask=jnp.zeros((0, 1), dtype=bool),
            denom=jnp.zeros(0, dtype=jnp.float64),
        )
    n_filters = len(filters)
    max_points = max(f.wave.size for f in filters)
    wave = np.zeros((n_filters, max_points), dtype=float)
    transmission = np.zeros((n_filters, max_points), dtype=float)
    valid_mask = np.zeros((n_filters, max_points), dtype=bool)
    denom = np.zeros(n_filters, dtype=float)
    for i, filt in enumerate(filters):
        n = filt.wave.size
        filt_wave = np.asarray(filt.wave, dtype=float)
        filt_trans = np.clip(np.asarray(filt.native_transmission, dtype=float), 0.0, None)
        wave[i, :n] = filt_wave
        transmission[i, :n] = filt_trans
        valid_mask[i, :n] = True
        denom[i] = max(float(np.trapezoid(filt_trans, filt_wave)), 1.0e-30)
        if n < max_points:
            step = max(float(filt_wave[-1] - filt_wave[-2]) if n > 1 else 1.0, 1.0e-6)
            pad = filt_wave[-1] + step * np.arange(1, max_points - n + 1, dtype=float)
            wave[i, n:] = pad
    wave0, dwave, last_index, uniform_transmission = _uniform_filter_grids(filters)
    return PackedFilterCurvesJax(
        wave=jnp.asarray(wave, dtype=jnp.float64),
        transmission=jnp.asarray(transmission, dtype=jnp.float64),
        denom=jnp.asarray(denom, dtype=jnp.float64),
        valid_mask=jnp.asarray(valid_mask, dtype=bool),
        uniform_wave0=jnp.asarray(wave0, dtype=jnp.float64),
        uniform_dwave=jnp.asarray(dwave, dtype=jnp.float64),
        uniform_last_index=jnp.asarray(last_index, dtype=jnp.float64),
        uniform_transmission=jnp.asarray(uniform_transmission, dtype=jnp.float64),
    )


UNIFORM_FILTER_GRID_MAX_POINTS = 20000


def _uniform_filter_grids(filters: Sequence[LoadedFilter]):
    """Resample native filter curves onto per-filter uniform wavelength grids.

    A curve that is already uniformly sampled (most published curves) keeps its own samples,
    so the lookup reproduces native linear interpolation exactly. Otherwise the step is an
    eighth of the median native spacing (capped at ``UNIFORM_FILTER_GRID_MAX_POINTS``
    samples), which follows the piecewise-linear curve closely. Each grid ends exactly on
    the curve's last sample.
    """
    starts, steps, lengths, curves = [], [], [], []
    for filt in filters:
        wave = np.asarray(filt.wave, dtype=float)
        trans = np.clip(np.asarray(filt.native_transmission, dtype=float), 0.0, None)
        span = max(float(wave[-1] - wave[0]), 1.0e-12)
        diffs = np.diff(wave)
        if diffs.size and np.allclose(diffs, diffs[0], rtol=1.0e-9, atol=0.0):
            n = wave.size
        else:
            target = float(np.median(diffs)) / 8.0 if diffs.size else span
            n = int(np.ceil(span / max(target, span / (UNIFORM_FILTER_GRID_MAX_POINTS - 1)))) + 1
        n = max(n, 2)
        step = span / (n - 1)
        grid = wave[0] + step * np.arange(n, dtype=float)
        grid[-1] = wave[-1]
        starts.append(float(wave[0]))
        steps.append(step)
        lengths.append(n)
        curves.append(np.interp(grid, wave, trans, left=0.0, right=0.0))
    table = np.zeros((len(filters), max(lengths)), dtype=float)
    for i, curve in enumerate(curves):
        table[i, : curve.size] = curve
    return np.array(starts), np.array(steps), np.array(lengths, dtype=float) - 1.0, table


def _trapezoid_weights(x: np.ndarray) -> np.ndarray:
    """Return linear weights equivalent to ``np.trapezoid(y, x)``.


    Parameters
    ----------
    x : numpy.ndarray
        1D sample coordinates, shape (n,).
    """
    x = np.asarray(x, dtype=float)
    weights = np.zeros_like(x, dtype=float)
    if x.size < 2:
        return weights
    dx = np.diff(x)
    weights[:-1] += 0.5 * dx
    weights[1:] += 0.5 * dx
    return weights


def _build_fixed_filter_projection_matrices(
    rest_wave: np.ndarray,
    packed_filters: PackedFilters,
    fixed_igm: np.ndarray,
    luminosity_distance_m: float,
    redshift: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build fixed-z matrices matching redshift/interpolate/filter projection.

    Parameters
    ----------
    rest_wave : numpy.ndarray
        Rest-frame model wavelength grid in Angstrom, shape (n_wave,).
    packed_filters : PackedFilters
        Padded filter metadata sampled on the observed-frame model grid.
    fixed_igm : numpy.ndarray
        IGM transmission at ``redshift`` on the rest-frame model grid, shape (n_wave,).
    luminosity_distance_m : float
        Luminosity distance in metres.
    redshift : float
        Fixed source redshift.
    """
    n_filters = packed_filters.interp_indices.shape[0]
    n_rest = len(rest_wave)
    lum_matrix = np.zeros((n_filters, n_rest), dtype=float)
    scalar_matrix = np.zeros((n_filters, n_rest), dtype=float)
    distance_scale = 4.0 * np.pi * max(float(luminosity_distance_m), 1.0e-12) ** 2 * max(1.0 + float(redshift), 1.0e-8)
    fixed_igm = np.asarray(fixed_igm, dtype=float)

    for i in range(n_filters):
        weighted_trans = np.where(packed_filters.valid_mask[i], packed_filters.transmission[i], 0.0)
        weighted_wave = packed_filters.work_wave[i]
        denom = max(float(np.trapezoid(weighted_trans, weighted_wave)), 1.0e-30)
        coeff = _trapezoid_weights(weighted_wave) * weighted_trans / denom
        coeff *= 1.0e-10 / 299792458.0 * 1.0e29 * float(packed_filters.effective_wavelength[i]) ** 2
        for idx, weight, c in zip(packed_filters.interp_indices[i], packed_filters.interp_weight[i], coeff):
            left = int(np.clip(idx, 0, n_rest - 1))
            right = int(np.clip(idx + 1, 0, n_rest - 1))
            wl = 1.0 - float(weight)
            wr = float(weight)
            lum_matrix[i, left] += c * wl * fixed_igm[left] / distance_scale
            lum_matrix[i, right] += c * wr * fixed_igm[right] / distance_scale
            scalar_matrix[i, left] += c * wl
            scalar_matrix[i, right] += c * wr
    return lum_matrix, scalar_matrix


def _build_filter_projection_matrices_for_redshift(
    rest_wave: np.ndarray,
    packed_filters: PackedFilters,
    igm: np.ndarray,
    luminosity_distance_m: float,
    redshift: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build photometric projection matrices for an arbitrary redshift.

    Parameters
    ----------
    rest_wave : numpy.ndarray
        Rest-frame model wavelength grid in Angstrom, shape (n_wave,).
    packed_filters : PackedFilters
        Packed filter metadata; ``work_wave`` gives observed-frame Angstrom samples.
    igm : numpy.ndarray
        IGM transmission at ``redshift`` on ``rest_wave``, shape (n_wave,).
    luminosity_distance_m : float
        Luminosity distance at ``redshift`` in metres.
    redshift : float
        Redshift at which to build the projection.
    """
    n_filters = packed_filters.interp_indices.shape[0]
    n_rest = len(rest_wave)
    lum_matrix = np.zeros((n_filters, n_rest), dtype=float)
    scalar_matrix = np.zeros((n_filters, n_rest), dtype=float)
    distance_scale = 4.0 * np.pi * max(float(luminosity_distance_m), 1.0e-12) ** 2 * max(1.0 + float(redshift), 1.0e-8)
    igm = np.asarray(igm, dtype=float)

    for i in range(n_filters):
        valid = np.asarray(packed_filters.valid_mask[i], dtype=bool)
        filt_wave = np.asarray(packed_filters.work_wave[i], dtype=float)
        filt_trans = np.where(valid, packed_filters.transmission[i], 0.0)
        denom = max(float(np.trapezoid(filt_trans, filt_wave)), 1.0e-30)
        coeff = _trapezoid_weights(filt_wave) * filt_trans / denom
        coeff *= 1.0e-10 / 299792458.0 * 1.0e29 * float(packed_filters.effective_wavelength[i]) ** 2
        rest_at_filter = filt_wave / max(1.0 + float(redshift), 1.0e-8)
        pos = np.searchsorted(rest_wave, rest_at_filter, side="right") - 1
        left = np.clip(pos, 0, n_rest - 1)
        right = np.clip(left + 1, 0, n_rest - 1)
        span = np.maximum(rest_wave[right] - rest_wave[left], 1.0e-30)
        weight_right = np.clip((rest_at_filter - rest_wave[left]) / span, 0.0, 1.0)
        in_range = valid & (rest_at_filter >= rest_wave[0]) & (rest_at_filter <= rest_wave[-1])
        for lidx, ridx, wr, c, ok in zip(left, right, weight_right, coeff, in_range):
            if not bool(ok):
                continue
            wl = 1.0 - float(wr)
            lum_matrix[i, int(lidx)] += c * wl * igm[int(lidx)] / distance_scale
            lum_matrix[i, int(ridx)] += c * float(wr) * igm[int(ridx)] / distance_scale
            scalar_matrix[i, int(lidx)] += c * wl
            scalar_matrix[i, int(ridx)] += c * float(wr)
    return lum_matrix, scalar_matrix


def _build_igm_cache_jax(rest_wave: np.ndarray) -> IGMCacheJax:
    """Build wavelength-only helpers for the CIGALE v2025.1 IGM model.

    This is a JAX translation of ``pcigale/sed_modules/redshifting.py`` from
    CIGALE v2025.1 (tag ``v2025.1``, commit
    ``29cb909fe2636800b4acdb1dfc7129d8c8494a24``).  Keep the high-order
    Lyman-series coefficient and the below-Lyman-limit treatment synchronized
    with that upstream implementation:
    https://gitlab.lam.fr/cigale/cigale/-/blob/v2025.1/pcigale/sed_modules/redshifting.py

    Parameters
    ----------
    rest_wave : numpy.ndarray
        Rest-frame model wavelength grid in Angstrom, shape (n_wave,).
    """
    wavelength = jnp.asarray(rest_wave, dtype=jnp.float64)
    n_transitions_low = 10
    n_transitions_max = 31
    lambda_limit = 912.0
    n_arr = jnp.arange(n_transitions_max, dtype=jnp.float64)
    lambda_n = jnp.where(n_arr >= 2, lambda_limit / (1.0 - 1.0 / jnp.maximum(n_arr * n_arr, 1.0)), 1.0)
    z_n = wavelength[None, :] / lambda_n[:, None] - 1.0
    n_eval = jnp.arange(3, n_transitions_max, dtype=jnp.float64)
    fact = jnp.array([1.0, 1.0, 1.0, 0.348, 0.179, 0.109, 0.0722, 0.0508, 0.0373, 0.0283], dtype=jnp.float64)
    fact_eval = jnp.where(n_eval <= 9.0, fact[n_eval.astype(jnp.int32)], 0.0)
    # CIGALE/Meiksin: tau_n = tau_9 * 720 / [n (n^2 - 1)] for n > 9.
    val_gt9_coeff = 720.0 / (n_eval * (n_eval * n_eval - 1.0))
    z_l = wavelength / lambda_limit - 1.0
    wl_ratio = wavelength / lambda_limit
    n = jnp.arange(n_transitions_low - 1, dtype=jnp.float64)
    factorial_n = jnp.exp(jax.scipy.special.gammaln(n + 1.0))
    term2 = jnp.sum(jnp.power(-1.0, n) / (factorial_n * (2.0 * n - 1.0)))
    ni = jnp.arange(1, n_transitions_low, dtype=jnp.float64)
    factorial_ni = jnp.exp(jax.scipy.special.gammaln(ni + 1.0))
    coeff = 2.0 * jnp.power(-1.0, ni) / (factorial_ni * ((6.0 * ni - 5.0) * (2.0 * ni - 1.0)))
    return IGMCacheJax(
        wavelength=wavelength,
        z_n=z_n,
        z_n2=z_n[2],
        z_eval=z_n[3:],
        z_n9=z_n[9],
        z_l=z_l,
        wl_ratio=wl_ratio,
        fact=fact,
        fact_eval=fact_eval,
        n_eval=n_eval,
        val_gt9_coeff=val_gt9_coeff,
        term2=term2,
        coeff=coeff,
    )


def _build_fixed_igm_jax(igm_cache: IGMCacheJax, redshift: float) -> jnp.ndarray:
    """Evaluate the CIGALE v2025.1 mean IGM transmission.

    CIGALE implements the Meiksin (2006) Lyman-series and continuum opacity.
    Below the Lyman limit it resets the continuum optical depths using the
    O'Meara et al. (2013) cross-section scaling, ``tau ∝ lambda^2.75``.  The
    calculation below deliberately follows CIGALE's operation order, including
    interpolation of the normalization at ``z_l = 0`` on the supplied grid.

    Parameters
    ----------
    igm_cache : IGMCacheJax
        Wavelength-only IGM terms from :func:`_build_igm_cache_jax`.
    redshift : float or jax.Array
        Source redshift.
    """
    n_transitions_low = 10
    gamma = 0.2788
    n0 = 0.25
    rest_wavelength = igm_cache.wavelength
    fact = igm_cache.fact
    fact_eval = igm_cache.fact_eval
    n_eval = igm_cache.n_eval
    z = jnp.asarray(redshift, dtype=jnp.float64)
    one_plus_z = 1.0 + z
    z_n2 = one_plus_z * (igm_cache.z_n2 + 1.0) - 1.0
    z_eval = one_plus_z * (igm_cache.z_eval + 1.0) - 1.0
    z_n9 = one_plus_z * (igm_cache.z_n9 + 1.0) - 1.0
    z_l = one_plus_z * (igm_cache.z_l + 1.0) - 1.0
    wl_ratio = one_plus_z * igm_cache.wl_ratio
    tau_a = jnp.where(z <= 4, 0.00211 * (1.0 + z) ** 3.7, 0.00058 * (1.0 + z) ** 4.5)
    tau2 = jnp.where(z <= 4, 0.00211 * (1.0 + z_n2) ** 3.7, 0.00058 * (1.0 + z_n2) ** 4.5)
    # A photon cannot be absorbed by a Lyman n->1 transition when the implied
    # absorber redshift is beyond the source or is negative.
    tau2 = jnp.where((z_n2 >= z) | (z_n2 < 0.0), 0.0, tau2)
    val_le5 = jnp.where(
        z_eval < 3.0,
        tau_a * fact_eval[:, None] * (0.25 * (1.0 + z_eval)) ** (1.0 / 3.0),
        tau_a * fact_eval[:, None] * (0.25 * (1.0 + z_eval)) ** (1.0 / 6.0),
    )
    val_6_9 = tau_a * fact_eval[:, None] * (0.25 * (1.0 + z_eval)) ** (1.0 / 3.0)
    tau9 = tau_a * fact[9] * (0.25 * (1.0 + z_n9)) ** (1.0 / 3.0)
    val_gt9 = tau9[None, :] * igm_cache.val_gt9_coeff[:, None]
    val_eval = jnp.where(
        n_eval[:, None] <= 5.0,
        val_le5,
        jnp.where(n_eval[:, None] <= 9.0, val_6_9, val_gt9),
    )
    valid_transition = (z_eval < z) & (z_eval >= 0.0)
    tau_taun = tau2 + jnp.sum(jnp.where(valid_transition, val_eval, 0.0), axis=0)
    w = z_l < z
    tau_l_igm = jnp.where(w, 0.805 * (1.0 + z_l) ** 3 * (1.0 / (1.0 + z_l) - 1.0 / (1.0 + z)), 0.0)
    term1 = gamma - jnp.exp(-1.0)
    term2 = igm_cache.term2
    term3 = (1.0 + z) * wl_ratio ** 1.5 - wl_ratio ** 2.5
    ni = jnp.arange(1, n_transitions_low, dtype=jnp.float64)
    coeff = igm_cache.coeff
    term4_terms = coeff[:, None] * (
        (1.0 + z) ** (2.5 - (3.0 * ni[:, None])) * wl_ratio[None, :] ** (3.0 * ni[:, None])
        - wl_ratio[None, :] ** 2.5
    )
    term4 = jnp.sum(term4_terms, axis=0)
    tau_l_lls = jnp.where(w, n0 * ((term1 - term2) * term3 - term4), 0.0)

    # CIGALE v2025.1 replaced the older ad-hoc suppression below 700 A with
    # the O'Meara et al. (2013) photoionization cross-section scaling.  Match
    # CIGALE exactly by interpolating the optical depths at the Lyman limit on
    # the active wavelength grid, then extending them as lambda^2.75.
    tau_norm_l_igm = jnp.interp(0.0, z_l, tau_l_igm)
    tau_norm_l_lls = jnp.interp(0.0, z_l, tau_l_lls)
    below_limit = z_l < 0.0
    damp_factor = jnp.power(jnp.maximum(z_l + 1.0, 0.0), 2.75)
    tau_l_igm = jnp.where(below_limit, tau_norm_l_igm * damp_factor, tau_l_igm)
    tau_l_lls = jnp.where(below_limit, tau_norm_l_lls * damp_factor, tau_l_lls)
    return jnp.exp(-tau_taun - tau_l_igm - tau_l_lls)


def _surviving_fraction_for_imf(lg_age_gyr: np.ndarray, ssp_imf: str) -> np.ndarray:
    """Return an IMF-consistent surviving stellar-mass fraction."""
    from dsps.imf.surviving_mstar import (
        CHABRIER_PARAMS,
        KROUPA_PARAMS,
        SALPETER_PARAMS,
        VAN_DOKKUM_PARAMS,
        surviving_mstar,
    )

    params_by_imf = {
        "chabrier_2003": CHABRIER_PARAMS,
        "salpeter_1955": SALPETER_PARAMS,
        "kroupa_2001": KROUPA_PARAMS,
        "van_dokkum_2008": VAN_DOKKUM_PARAMS,
    }
    try:
        params = params_by_imf[str(ssp_imf)]
    except KeyError as exc:
        raise ValueError(f"Unsupported SSP IMF for surviving-mass calculation: {ssp_imf!r}.") from exc
    return np.asarray(surviving_mstar(np.asarray(lg_age_gyr, dtype=float) + 9.0, **params), dtype=float)


def _ssp_surviving_fraction(ssp_data: SSPData, ssp_imf: str) -> np.ndarray:
    """Return the surviving stellar-mass fraction of each SSP.

    Uses the library's own ``ssp_surviving_mstar`` table, shape ``(n_met, n_age)``,
    when the SSP file provides one. Otherwise returns the DSPS fitting function
    for ``ssp_imf``, shape ``(n_age,)``, which is calibrated to FSPS.

    Parameters
    ----------
    ssp_data : SSPData
        Loaded SSP grids.
    ssp_imf : str
        IMF of the SSP library; selects the DSPS calibration when the file has no table.
    """
    table = getattr(ssp_data, "ssp_surviving_mstar", None)
    if table is None:
        return _surviving_fraction_for_imf(ssp_data.ssp_lg_age_gyr, ssp_imf)
    table = np.asarray(table, dtype=float)
    expected = (np.size(ssp_data.ssp_lgmet), np.size(ssp_data.ssp_lg_age_gyr))
    if table.shape != expected:
        raise ValueError(
            f"ssp_surviving_mstar must have shape (n_met, n_age) = {expected}; got {table.shape}."
        )
    if not np.all(np.isfinite(table)) or np.any(table <= 0.0) or np.any(table > 1.0):
        raise ValueError("ssp_surviving_mstar must be finite and in (0, 1].")
    return table


def _build_host_basis(rest_wave: np.ndarray, ssp_data: SSPData, ssp_imf: str = "kroupa_2001") -> HostBasis:
    """Precompute the SSP basis on the model rest-wave grid.

    Parameters
    ----------
    rest_wave : numpy.ndarray
        Rest-frame wavelength grid in Angstrom, shape (n_wave,).
    ssp_data : SSPData
        DSPS SSP grids (L_nu in Lsun/Hz per Msun).
    ssp_imf : str
        IMF of the SSP library; selects the surviving stellar-mass fractions
        when the SSP file has no ``ssp_surviving_mstar`` table.
    """
    # Key by content, not by the memory address of ssp_flux: a freed array's
    # address can be reused by a different library (for example the same
    # templates with or without an ssp_surviving_mstar table).
    cache_key = (
        _array_content_key(ssp_data.ssp_flux),
        _array_content_key(ssp_data.ssp_wave),
        _array_content_key(ssp_data.ssp_lg_age_gyr),
        _array_content_key(getattr(ssp_data, "ssp_surviving_mstar", None)),
        _array_content_key(rest_wave),
        str(ssp_imf),
    )
    cached = _HOST_BASIS_CACHE.get(cache_key)
    if cached is not None:
        _HOST_BASIS_CACHE[cache_key] = _HOST_BASIS_CACHE.pop(cache_key)  # most recent last
        return cached
    ssp_llambda = _lnu_lsun_per_hz_to_llambda_w_per_a_np(
        ssp_data.ssp_wave[None, None, :],
        ssp_data.ssp_flux,
    )
    n_ly_per_msun, ly_lum_per_msun = _ssp_lyman_basis_np(ssp_data.ssp_wave, ssp_llambda)
    rest_llambda = np.empty(
        (ssp_data.ssp_flux.shape[0], ssp_data.ssp_flux.shape[1], rest_wave.size),
        dtype=float,
    )
    for i in range(ssp_data.ssp_flux.shape[0]):
        for j in range(ssp_data.ssp_flux.shape[1]):
            rest_llambda[i, j] = np.interp(
                rest_wave,
                ssp_data.ssp_wave,
                ssp_llambda[i, j],
                left=0.0,
                right=0.0,
            )
    surviving_frac_by_age = _ssp_surviving_fraction(ssp_data, ssp_imf)
    loaded = HostBasis(
        rest_llambda=rest_llambda,
        surviving_frac_by_age=surviving_frac_by_age,
        n_ly_per_msun=n_ly_per_msun,
        ly_lum_per_msun=ly_lum_per_msun,
    )
    _HOST_BASIS_CACHE[cache_key] = loaded
    while len(_HOST_BASIS_CACHE) > _HOST_BASIS_CACHE_SIZE:
        del _HOST_BASIS_CACHE[next(iter(_HOST_BASIS_CACHE))]
    return loaded


def _build_host_basis_jax(ssp_data: SSPData, host_basis: HostBasis, gal_t_table: np.ndarray) -> HostBasisJax:
    """Convert frequently used host-basis arrays into JAX arrays once per context.

    Parameters
    ----------
    ssp_data : SSPData
        DSPS SSP grids supplying metallicity and age axes.
    host_basis : HostBasis
        NumPy host basis from :func:`_build_host_basis`.
    gal_t_table : numpy.ndarray
        Cosmic-time grid for SFH evaluation in Gyr, shape (n_t,).
    """
    # The SSP basis is the largest array read in each model evaluation, so it is
    # stored in float32, divided by its maximum (see ``HostBasisJax``).
    scale = float(np.max(np.abs(host_basis.rest_llambda))) if np.size(host_basis.rest_llambda) else 1.0
    scale = scale if np.isfinite(scale) and scale > 0.0 else 1.0
    return HostBasisJax(
        ssp_lgmet=jnp.asarray(ssp_data.ssp_lgmet, dtype=jnp.float64),
        ssp_lg_age_gyr=jnp.asarray(ssp_data.ssp_lg_age_gyr, dtype=jnp.float64),
        rest_llambda=jnp.asarray(np.asarray(host_basis.rest_llambda) / scale, dtype=jnp.float32),
        rest_llambda_scale=jnp.asarray(scale, dtype=jnp.float64),
        surviving_frac_by_age=jnp.asarray(host_basis.surviving_frac_by_age, dtype=jnp.float64),
        n_ly_per_msun=jnp.asarray(host_basis.n_ly_per_msun, dtype=jnp.float64),
        ly_lum_per_msun=jnp.asarray(host_basis.ly_lum_per_msun, dtype=jnp.float64),
        gal_t_table=jnp.asarray(gal_t_table, dtype=jnp.float64),
    )


def _build_rest_template_cache(
    rest_wave: np.ndarray, templates: LoadedTemplates
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate static templates onto the model rest-wave grid once per context.

    Parameters
    ----------
    rest_wave : numpy.ndarray
        Rest-frame model wavelength grid in Angstrom, shape (n_wave,).
    templates : LoadedTemplates
        Fe II and host-dust templates on their native wavelength grids.
    """
    cache_key = (
        _array_content_key(templates.feii_wave),
        _array_content_key(templates.feii_lumin),
        _array_content_key(templates.dust_wave),
        _array_content_key(templates.dust_lumin),
        _array_content_key(templates.dl07_single_u),
        _array_content_key(templates.dl07_powerlaw),
        _array_content_key(rest_wave),
    )
    cached = _REST_TEMPLATE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    feii_template_on_rest = np.interp(rest_wave, templates.feii_wave, np.clip(templates.feii_lumin, 0.0, None), left=0.0, right=0.0)
    dust_lumin_rest = np.empty((templates.dust_lumin.shape[0], rest_wave.size), dtype=float)
    for i in range(templates.dust_lumin.shape[0]):
        dust_lumin_rest[i] = np.interp(rest_wave, templates.dust_wave, templates.dust_lumin[i], left=0.0, right=0.0)
    dl07_shape = (*templates.dl07_single_u.shape[:2], rest_wave.size)
    dl07_single_u_rest = np.empty(dl07_shape, dtype=float)
    dl07_powerlaw_rest = np.empty(dl07_shape, dtype=float)
    for iq in range(dl07_shape[0]):
        for iu in range(dl07_shape[1]):
            dl07_single_u_rest[iq, iu] = np.interp(
                rest_wave, templates.dust_wave, templates.dl07_single_u[iq, iu], left=0.0, right=0.0
            )
            dl07_powerlaw_rest[iq, iu] = np.interp(
                rest_wave, templates.dust_wave, templates.dl07_powerlaw[iq, iu], left=0.0, right=0.0
            )
    loaded = (
        feii_template_on_rest.astype(float),
        dust_lumin_rest.astype(float),
        dl07_single_u_rest,
        dl07_powerlaw_rest,
    )
    _REST_TEMPLATE_CACHE[cache_key] = loaded
    return loaded


def _load_nebular_templates_jax(enabled: bool) -> NebularTemplatesJax:
    """Load compact CIGALE v2025.1 nebular template grids as JAX arrays.

    Parameters
    ----------
    enabled : bool
        If False, return a 1-element zero placeholder instead of loading the grids.
    """
    if not enabled:
        z = jnp.asarray([0.02], dtype=jnp.float64)
        u = jnp.asarray([-2.0], dtype=jnp.float64)
        ne = jnp.asarray([100.0], dtype=jnp.float64)
        wave = jnp.asarray([5000.0], dtype=jnp.float64)
        zeros4 = jnp.zeros((1, 1, 1, 1), dtype=jnp.float64)
        return NebularTemplatesJax(z, u, ne, wave, zeros4, wave, zeros4)
    cached = _NEBULAR_TEMPLATE_CACHE.get("cigale-v2025.1")
    if cached is not None:
        return cached
    line_path = _package_resource_path("resources/nebular/nebular_lines.npz")
    cont_path = _package_resource_path("resources/nebular/nebular_continuum.npz")
    with np.load(line_path) as lines, np.load(cont_path) as cont:
        loaded = NebularTemplatesJax(
            z_grid=jnp.asarray(lines["z_grid"], dtype=jnp.float64),
            logu_grid=jnp.asarray(lines["logu_grid"], dtype=jnp.float64),
            ne_grid=jnp.asarray(lines["ne_grid"], dtype=jnp.float64),
            line_wave_a=jnp.asarray(lines["line_wave_a"], dtype=jnp.float64),
            line_lumin_per_photon=jnp.asarray(lines["line_lumin_per_photon"], dtype=jnp.float64),
            continuum_wave_a=jnp.asarray(cont["continuum_wave_a"], dtype=jnp.float64),
            continuum_lumin_per_a_per_photon=jnp.asarray(cont["continuum_lumin_per_a_per_photon"], dtype=jnp.float64),
        )
    _NEBULAR_TEMPLATE_CACHE["cigale-v2025.1"] = loaded
    return loaded


def _interp_grid_axis_np(grid: np.ndarray, value: float, *, log_scale: bool = False) -> tuple[int, int, float]:
    """Return bracketing indices and interpolation weight for one template axis.

    Parameters
    ----------
    grid : numpy.ndarray
        Ascending 1D template axis values.
    value : float
        Coordinate to bracket; clipped to the grid range.
    log_scale : bool
        Interpolate in log10 of the grid and value.
    """
    grid = np.asarray(grid, dtype=float)
    x_grid = np.log10(np.clip(grid, 1.0e-300, None)) if log_scale else grid
    x = np.log10(max(float(value), 1.0e-300)) if log_scale else float(value)
    x = float(np.clip(x, x_grid[0], x_grid[-1]))
    upper = int(np.clip(np.searchsorted(x_grid, x, side="right"), 1, grid.size - 1))
    lower = upper - 1
    denom = max(float(x_grid[upper] - x_grid[lower]), 1.0e-300)
    weight = float(np.clip((x - x_grid[lower]) / denom, 0.0, 1.0))
    return lower, upper, weight


def _trilinear_nebular_grid_np(
    values: np.ndarray,
    z_grid: np.ndarray,
    logu_grid: np.ndarray,
    ne_grid: np.ndarray,
    zgas: float,
    logu: float,
    ne: float,
) -> np.ndarray:
    """Interpolate a nebular template grid in log Z, log U, and log density.

    Parameters
    ----------
    values : numpy.ndarray
        Template grid of shape (n_z, n_logu, n_ne, ...).
    z_grid : numpy.ndarray
        Gas metallicity (absolute Z) axis, shape (n_z,).
    logu_grid : numpy.ndarray
        log10 ionization parameter axis, shape (n_logu,).
    ne_grid : numpy.ndarray
        Electron density axis in cm^-3, shape (n_ne,).
    zgas : float
        Gas metallicity (absolute Z); interpolated in log10.
    logu : float
        log10 ionization parameter.
    ne : float
        Electron density in cm^-3; interpolated in log10.
    """
    z0, z1, wz = _interp_grid_axis_np(z_grid, zgas, log_scale=True)
    u0, u1, wu = _interp_grid_axis_np(logu_grid, logu, log_scale=False)
    n0, n1, wn = _interp_grid_axis_np(ne_grid, ne, log_scale=True)

    c000 = values[z0, u0, n0]
    c001 = values[z0, u0, n1]
    c010 = values[z0, u1, n0]
    c011 = values[z0, u1, n1]
    c100 = values[z1, u0, n0]
    c101 = values[z1, u0, n1]
    c110 = values[z1, u1, n0]
    c111 = values[z1, u1, n1]

    c00 = c000 * (1.0 - wn) + c001 * wn
    c01 = c010 * (1.0 - wn) + c011 * wn
    c10 = c100 * (1.0 - wn) + c101 * wn
    c11 = c110 * (1.0 - wn) + c111 * wn
    c0 = c00 * (1.0 - wu) + c01 * wu
    c1 = c10 * (1.0 - wu) + c11 * wu
    return c0 * (1.0 - wz) + c1 * wz


def _flux_conserving_line_gaussians_np(
    wave: np.ndarray,
    line_wave: np.ndarray,
    line_lumin: np.ndarray,
    width_kms: float,
) -> np.ndarray:
    """Evaluate CIGALE-style Gaussian line profiles preserving integrated luminosity.

    Parameters
    ----------
    wave : numpy.ndarray
        Rest-frame evaluation wavelengths in Angstrom, shape (n_wave,).
    line_wave : numpy.ndarray
        Rest-frame line centres in Angstrom, shape (n_lines,).
    line_lumin : numpy.ndarray
        Integrated line luminosities, shape (n_lines,).
    width_kms : float
        Gaussian line FWHM in km/s.
    """
    wave = np.asarray(wave, dtype=float)
    line_wave = np.asarray(line_wave, dtype=float)
    line_lumin = np.asarray(line_lumin, dtype=float)
    fwhm_wave = np.maximum(line_wave * float(width_kms) / 299792.458, 1.0e-8)
    sigma = fwhm_wave / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    z = (wave[:, None] - line_wave[None, :]) / np.maximum(sigma[None, :], 1.0e-12)
    profile = np.exp(-0.5 * z * z) / np.maximum(sigma[None, :] * np.sqrt(2.0 * np.pi), 1.0e-30)
    return np.sum(line_lumin[None, :] * profile, axis=1)


def _build_fixed_nebular_line_profile(
    rest_wave: np.ndarray,
    cfg: FitConfig,
    templates: NebularTemplatesJax,
) -> np.ndarray | None:
    """Precompute fixed nebular line profile per ionizing photon when shape is static.

    Parameters
    ----------
    rest_wave : numpy.ndarray
        Rest-frame model wavelength grid in Angstrom, shape (n_wave,).
    cfg : FitConfig
        Fit configuration supplying nebular settings and priors.
    templates : NebularTemplatesJax
        Native-grid CIGALE nebular line and continuum templates.
    """
    neb = cfg.nebular
    if not (cfg.galaxy.fit_host and neb.enabled and neb.emission):
        return np.zeros_like(rest_wave, dtype=float)
    prior_config = cfg.prior_config.to_mapping()
    shape_keys = {"nebular_logU", "nebular_zgas", "nebular_ne", "nebular_lines_width"}
    if cfg.galaxy.tie_stellar_nebular_metallicity:
        # A stellar-metallicity prior becomes the shared gas-metallicity prior.
        shape_keys.add("gal_lgmet")
    if any(key in prior_config for key in shape_keys):
        return None
    if neb.zgas is None and not cfg.galaxy.tie_stellar_nebular_metallicity:
        return None
    fixed_zgas = (
        float(neb.zgas)
        if neb.zgas is not None
        else float(cfg.galaxy.stellar_metallicity)
    )

    z_grid = np.asarray(templates.z_grid, dtype=float)
    logu_grid = np.asarray(templates.logu_grid, dtype=float)
    ne_grid = np.asarray(templates.ne_grid, dtype=float)
    line_wave = np.asarray(templates.line_wave_a, dtype=float)
    line_lumin_per_photon = np.asarray(templates.line_lumin_per_photon, dtype=float)
    cache_key = (
        float(rest_wave[0]),
        float(rest_wave[-1]),
        int(rest_wave.size),
        fixed_zgas,
        float(neb.logU),
        float(neb.ne),
        float(neb.lines_width),
    )
    cached = _FIXED_NEBULAR_LINE_PROFILE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    line_lumin_interp = _trilinear_nebular_grid_np(
        line_lumin_per_photon,
        z_grid,
        logu_grid,
        ne_grid,
        fixed_zgas,
        float(neb.logU),
        float(neb.ne),
    )
    profile = _flux_conserving_line_gaussians_np(
        rest_wave,
        line_wave,
        line_lumin_interp,
        float(neb.lines_width),
    ).astype(float)
    _FIXED_NEBULAR_LINE_PROFILE_CACHE[cache_key] = profile
    return profile


def _build_nebular_rest_templates_jax(
    rest_wave: np.ndarray,
    cfg: FitConfig,
    templates: NebularTemplatesJax,
) -> NebularRestTemplatesJax:
    """Precompute nebular template grids on the model rest-wavelength grid.

    Parameters
    ----------
    rest_wave : numpy.ndarray
        Rest-frame model wavelength grid in Angstrom, shape (n_wave,).
    cfg : FitConfig
        Fit configuration supplying nebular settings and priors.
    templates : NebularTemplatesJax
        Native-grid CIGALE nebular line and continuum templates.
    """
    if not (cfg.galaxy.fit_host and cfg.nebular.enabled):
        zeros = np.zeros((1, 1, 1, rest_wave.size), dtype=float)
        return NebularRestTemplatesJax(
            line_profile_per_photon=jnp.asarray(zeros, dtype=jnp.float64),
            continuum_lumin_per_a_per_photon=jnp.asarray(zeros, dtype=jnp.float64),
        )

    prior_config = cfg.prior_config.to_mapping()
    line_width_fixed = "nebular_lines_width" not in prior_config
    cache_key = (
        float(rest_wave[0]),
        float(rest_wave[-1]),
        int(rest_wave.size),
        bool(cfg.galaxy.fit_host and cfg.nebular.enabled and cfg.nebular.emission),
        bool(line_width_fixed),
        float(cfg.nebular.lines_width),
        tuple(np.asarray(templates.z_grid, dtype=float).tolist()),
        tuple(np.asarray(templates.logu_grid, dtype=float).tolist()),
        tuple(np.asarray(templates.ne_grid, dtype=float).tolist()),
    )
    cached = _NEBULAR_REST_TEMPLATE_CACHE.get(cache_key)
    if cached is not None:
        line_grid, continuum_grid = cached
        return NebularRestTemplatesJax(
            line_profile_per_photon=None if line_grid is None else jnp.asarray(line_grid, dtype=jnp.float64),
            continuum_lumin_per_a_per_photon=jnp.asarray(continuum_grid, dtype=jnp.float64),
        )

    continuum_native = np.asarray(templates.continuum_lumin_per_a_per_photon, dtype=float)
    continuum_wave = np.asarray(templates.continuum_wave_a, dtype=float)
    continuum_flat = continuum_native.reshape((-1, continuum_native.shape[-1]))
    continuum_rest = np.empty((continuum_flat.shape[0], rest_wave.size), dtype=float)
    for i, row in enumerate(continuum_flat):
        continuum_rest[i] = np.interp(rest_wave, continuum_wave, row, left=0.0, right=0.0)
    continuum_rest = continuum_rest.reshape(continuum_native.shape[:3] + (rest_wave.size,))

    line_grid = None
    if cfg.nebular.emission and line_width_fixed:
        line_wave = np.asarray(templates.line_wave_a, dtype=float)
        line_lumin = np.asarray(templates.line_lumin_per_photon, dtype=float)
        fwhm_wave = np.maximum(line_wave * float(cfg.nebular.lines_width) / 299792.458, 1.0e-8)
        sigma = fwhm_wave / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        z = (rest_wave[:, None] - line_wave[None, :]) / np.maximum(sigma[None, :], 1.0e-12)
        profile_matrix = np.exp(-0.5 * z * z) / np.maximum(sigma[None, :] * np.sqrt(2.0 * np.pi), 1.0e-30)
        line_grid = np.tensordot(line_lumin, profile_matrix.T, axes=([-1], [0]))

    _NEBULAR_REST_TEMPLATE_CACHE[cache_key] = (line_grid, continuum_rest)
    return NebularRestTemplatesJax(
        line_profile_per_photon=None if line_grid is None else jnp.asarray(line_grid, dtype=jnp.float64),
        continuum_lumin_per_a_per_photon=jnp.asarray(continuum_rest, dtype=jnp.float64),
    )


def _redshift_projection_grid(cfg: FitConfig) -> np.ndarray:
    """Return the redshift grid used for cached photometric projection.

    Parameters
    ----------
    cfg : FitConfig
        Fit configuration supplying the redshift prior/estimate and grid settings.
    """
    n_grid = max(int(cfg.likelihood.redshift_projection_n_grid), 2)
    redshift_pdf = cfg.prior_config.to_mapping().get("redshift_pdf")
    if redshift_pdf is not None:
        z_grid = np.asarray(redshift_pdf["z_grid"], dtype=float)
        low = float(z_grid[0])
        high = float(z_grid[-1])
    else:
        sigma = max(float(cfg.observation.redshift_err), 1.0e-3)
        width = max(float(cfg.likelihood.redshift_projection_sigma), 1.0) * sigma
        low = max(1.0e-8, float(cfg.observation.redshift) - width)
        high = max(low + 1.0e-6, float(cfg.observation.redshift) + width)
    return np.linspace(low, high, n_grid, dtype=float)


def _build_igm_redshift_table_jax(igm_cache: IGMCacheJax, cfg: FitConfig) -> IGMRedshiftTableJax | None:
    """Tabulate the exact IGM transmission over the photo-z redshift range.

    Only rest wavelengths where the transmission differs from 1 anywhere on the grid
    (blueward of Ly-alpha) are stored; the rest are exactly 1.
    """
    n_grid = int(cfg.likelihood.igm_redshift_table_n_grid)
    if not cfg.observation.fits_redshift or n_grid < 2:
        return None
    z_proj = _redshift_projection_grid(cfg)
    z_grid = np.linspace(float(z_proj[0]), float(z_proj[-1]), n_grid)
    table = np.asarray(jax.vmap(lambda z: _build_fixed_igm_jax(igm_cache, z))(jnp.asarray(z_grid)), dtype=float)
    columns = np.flatnonzero(np.any(table != 1.0, axis=0))
    return IGMRedshiftTableJax(
        z0=jnp.asarray(z_grid[0], dtype=jnp.float64),
        dz=jnp.asarray(z_grid[1] - z_grid[0], dtype=jnp.float64),
        columns=columns,
        table=jnp.asarray(table[:, columns], dtype=jnp.float64),
    )


def _build_redshift_projection_cache_jax(
    rest_wave: np.ndarray,
    packed_filters: PackedFilters,
    igm_cache: IGMCacheJax,
    cfg: FitConfig,
    cosmology: FlatLambdaCDM,
) -> RedshiftProjectionCacheJax | None:
    """Precompute filter projection matrices over redshift for photo-z fits.

    Parameters
    ----------
    rest_wave : numpy.ndarray
        Rest-frame model wavelength grid in Angstrom, shape (n_wave,).
    packed_filters : PackedFilters
        Packed filter metadata; ``work_wave`` gives observed-frame Angstrom samples.
    igm_cache : IGMCacheJax
        Wavelength-only IGM terms on ``rest_wave``.
    cfg : FitConfig
        Fit configuration; the cache is built only for fitted redshift with the cache enabled.
    cosmology : astropy.cosmology.FlatLambdaCDM
        Cosmology used for luminosity distances on the grid.
    """
    if not (cfg.observation.fits_redshift and cfg.likelihood.use_redshift_projection_cache):
        return None
    z_grid = _redshift_projection_grid(cfg)
    cache_key = (
        float(rest_wave[0]),
        float(rest_wave[-1]),
        int(rest_wave.size),
        tuple(np.round(z_grid, 12).tolist()),
        tuple(np.asarray(packed_filters.effective_wavelength, dtype=float).tolist()),
        tuple(np.round(np.asarray(packed_filters.work_wave, dtype=float).ravel(), 8).tolist()),
        tuple(np.round(np.asarray(packed_filters.transmission, dtype=float).ravel(), 12).tolist()),
        tuple(np.asarray(packed_filters.valid_mask, dtype=bool).ravel().tolist()),
        cfg.galaxy.cosmology_h0,
        cfg.galaxy.cosmology_om0,
    )
    cached = _REDSHIFT_PROJECTION_CACHE.get(cache_key)
    if cached is not None:
        z_cached, lum_cached, scalar_cached = cached
        return RedshiftProjectionCacheJax(
            redshift_grid=jnp.asarray(z_cached, dtype=jnp.float64),
            filter_projection=jnp.asarray(lum_cached, dtype=jnp.float64),
            scalar_projection=jnp.asarray(scalar_cached, dtype=jnp.float64),
        )

    lum_mats = []
    scalar_mats = []
    for z in z_grid:
        d_l = float(cosmology.luminosity_distance(max(float(z), 0.0)).to_value(u.m))
        igm = np.asarray(_build_fixed_igm_jax(igm_cache, float(z)), dtype=float)
        lum, scalar = _build_filter_projection_matrices_for_redshift(
            rest_wave,
            packed_filters,
            igm,
            d_l,
            float(z),
        )
        lum_mats.append(lum)
        scalar_mats.append(scalar)
    lum_grid = np.asarray(lum_mats, dtype=float)
    scalar_grid = np.asarray(scalar_mats, dtype=float)
    _REDSHIFT_PROJECTION_CACHE[cache_key] = (z_grid, lum_grid, scalar_grid)
    return RedshiftProjectionCacheJax(
        redshift_grid=jnp.asarray(z_grid, dtype=jnp.float64),
        filter_projection=jnp.asarray(lum_grid, dtype=jnp.float64),
        scalar_projection=jnp.asarray(scalar_grid, dtype=jnp.float64),
    )


def _attenuation_curve_np(wave_rest: np.ndarray, opt_index: float, nir_index: float, norm: float, lam_break: float) -> np.ndarray:
    """NumPy version of the broken power-law attenuation curve.

    Parameters
    ----------
    wave_rest : numpy.ndarray
        Rest-frame wavelengths in Angstrom.
    opt_index : float
        Power-law index blueward of ``lam_break``.
    nir_index : float
        Power-law index redward of ``lam_break``.
    norm : float
        Curve value at ``lam_break``.
    lam_break : float
        Break wavelength in Angstrom (rest frame).
    """
    wave_rest = np.asarray(wave_rest, dtype=float)
    index = np.where(wave_rest < float(lam_break), float(opt_index), float(nir_index))
    return float(norm) * (wave_rest / float(lam_break)) ** index


def _trapezoid_weights_axis1(x: np.ndarray) -> np.ndarray:
    """Return trapezoid weights for each row of a 2D coordinate array.

    Parameters
    ----------
    x : numpy.ndarray
        2D coordinates, shape (n_rows, n); weights are computed along axis 1.
    """
    x = np.asarray(x, dtype=float)
    weights = np.zeros_like(x, dtype=float)
    if x.shape[1] == 1:
        return weights
    dx = np.diff(x, axis=1)
    weights[:, 0] = 0.5 * dx[:, 0]
    weights[:, -1] = 0.5 * dx[:, -1]
    if x.shape[1] > 2:
        weights[:, 1:-1] = 0.5 * (dx[:, :-1] + dx[:, 1:])
    return weights


def _build_fixed_local_line_projection_cache_jax(
    cfg: FitConfig,
    templates: LoadedTemplates,
    filters: Sequence[LoadedFilter],
    redshift: float,
    luminosity_distance_m: float,
    fixed_igm: np.ndarray,
) -> FixedLocalLineProjectionCacheJax | None:
    """Precompute fixed-z local AGN line filter projection terms over width.

    Parameters
    ----------
    cfg : FitConfig
        Fit configuration with local-line cache settings and the rest-wave grid definition.
    templates : LoadedTemplates
        Loaded templates supplying AGN line rest wavelengths in Angstrom.
    filters : Sequence[LoadedFilter]
        Prepared filters, one per photometric band.
    redshift : float
        Fixed source redshift.
    luminosity_distance_m : float
        Luminosity distance in metres.
    fixed_igm : numpy.ndarray
        IGM transmission at ``redshift`` on the rest-frame model grid, shape (n_wave,).
    """
    if not (
        cfg.likelihood.use_local_line_photometry
        and cfg.likelihood.use_fixed_local_line_cache
        and cfg.agn.fit_agn
        and templates.line_wave.size > 0
    ):
        return None
    n_width = max(int(cfg.likelihood.fixed_local_line_cache_n_width), 2)
    width_min = max(float(cfg.likelihood.fixed_local_line_cache_min_width_kms), 1.0e-6)
    width_max = max(float(cfg.likelihood.fixed_local_line_cache_max_width_kms), width_min * (1.0 + 1.0e-6))
    width_grid = np.geomspace(width_min, width_max, n_width).astype(float)
    log_width_grid = np.log(width_grid)
    line_wave = np.asarray(templates.line_wave, dtype=float)
    offsets = np.linspace(-3.0, 3.0, 9, dtype=float)
    cache_key = (
        tuple(np.round(line_wave, 8).tolist()),
        tuple(np.round(width_grid, 8).tolist()),
        float(redshift),
        float(luminosity_distance_m),
        tuple(float(f.effective_wavelength) for f in filters),
        tuple(tuple(np.round(np.asarray(f.wave, dtype=float), 8).tolist()) for f in filters),
        tuple(tuple(np.round(np.asarray(f.native_transmission, dtype=float), 12).tolist()) for f in filters),
        tuple(np.round(np.asarray(fixed_igm, dtype=float), 12).tolist()),
    )
    cached = _FIXED_LOCAL_LINE_PROJECTION_CACHE.get(cache_key)
    if cached is not None:
        cached_log_width, profile_norm, attenuation_curve, projection_weight, rest_line_wave_grid = cached
        return FixedLocalLineProjectionCacheJax(
            log_width_grid=jnp.asarray(cached_log_width, dtype=jnp.float64),
            profile_norm=jnp.asarray(profile_norm, dtype=jnp.float64),
            attenuation_curve=jnp.asarray(attenuation_curve, dtype=jnp.float64),
            projection_weight=jnp.asarray(projection_weight, dtype=jnp.float64),
            rest_line_wave=jnp.asarray(rest_line_wave_grid, dtype=jnp.float64),
        )

    n_lines = line_wave.size
    n_local = offsets.size
    n_filters = len(filters)
    profile_norm = np.empty((n_width, n_lines, n_local), dtype=float)
    attenuation_curve = np.empty_like(profile_norm)
    rest_line_wave_grid = np.empty_like(profile_norm)
    projection_weight = np.empty((n_width, n_filters, n_lines, n_local), dtype=float)
    distance_scale = 4.0 * np.pi * max(float(luminosity_distance_m), 1.0e-12) ** 2 * max(1.0 + float(redshift), 1.0e-8)
    fixed_igm = np.asarray(fixed_igm, dtype=float)
    rest_wave = np.geomspace(cfg.galaxy.rest_wave_min, cfg.galaxy.rest_wave_max, cfg.galaxy.n_wave).astype(float)

    for iw, width in enumerate(width_grid):
        fwhm_wave = np.maximum(line_wave * (float(width) * 1000.0) / 299792458.0, 1.0e-8)
        sigma = fwhm_wave / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        rest_line_wave = np.maximum(line_wave[:, None] + offsets[None, :] * fwhm_wave[:, None], 1.0e-6)
        z = (rest_line_wave - line_wave[:, None]) / np.maximum(sigma[:, None], 1.0e-12)
        norm = 5100.0 / np.sqrt(np.pi * sigma * sigma)
        profile_norm[iw] = np.exp(-0.5 * z * z) * norm[:, None]
        attenuation_curve[iw] = _attenuation_curve_np(rest_line_wave, -1.2, -3.0, 1.2, 11000.0)
        rest_line_wave_grid[iw] = rest_line_wave
        igm_local = np.interp(rest_line_wave, rest_wave, fixed_igm, left=0.0, right=0.0)
        obs_line_wave = rest_line_wave * (1.0 + float(redshift))
        trap_weights = _trapezoid_weights_axis1(obs_line_wave)
        for ifilt, filt in enumerate(filters):
            filt_wave = np.asarray(filt.wave, dtype=float)
            filt_trans = np.clip(np.asarray(filt.native_transmission, dtype=float), 0.0, None)
            denom = max(float(np.trapezoid(filt_trans, filt_wave)), 1.0e-30)
            trans = np.interp(obs_line_wave, filt_wave, filt_trans, left=0.0, right=0.0)
            conv = 1.0e-10 / 299792458.0 * 1.0e29 * float(filt.effective_wavelength) ** 2
            projection_weight[iw, ifilt] = conv * trap_weights * trans * igm_local / denom / distance_scale

    _FIXED_LOCAL_LINE_PROJECTION_CACHE[cache_key] = (log_width_grid, profile_norm, attenuation_curve, projection_weight, rest_line_wave_grid)
    return FixedLocalLineProjectionCacheJax(
        log_width_grid=jnp.asarray(log_width_grid, dtype=jnp.float64),
        profile_norm=jnp.asarray(profile_norm, dtype=jnp.float64),
        attenuation_curve=jnp.asarray(attenuation_curve, dtype=jnp.float64),
        projection_weight=jnp.asarray(projection_weight, dtype=jnp.float64),
        rest_line_wave=jnp.asarray(rest_line_wave_grid, dtype=jnp.float64),
    )


def _build_fixed_local_nebular_line_projection_cache_jax(
    cfg: FitConfig,
    nebular_templates: NebularTemplatesJax,
    filters: Sequence[LoadedFilter],
    redshift: float,
    luminosity_distance_m: float,
    fixed_igm: np.ndarray,
) -> FixedLocalNebularLineProjectionCacheJax | None:
    """Precompute fixed-z local nebular line filter projection terms over width.

    Parameters
    ----------
    cfg : FitConfig
        Fit configuration with local-line cache and nebular settings.
    nebular_templates : NebularTemplatesJax
        Nebular templates supplying line rest wavelengths in Angstrom.
    filters : Sequence[LoadedFilter]
        Prepared filters, one per photometric band.
    redshift : float
        Fixed source redshift.
    luminosity_distance_m : float
        Luminosity distance in metres.
    fixed_igm : numpy.ndarray
        IGM transmission at ``redshift`` on the rest-frame model grid, shape (n_wave,).
    """
    if not (
        cfg.likelihood.use_local_line_photometry
        and cfg.likelihood.use_fixed_local_line_cache
        and cfg.galaxy.fit_host
        and cfg.nebular.enabled
        and cfg.nebular.emission
        and nebular_templates.line_wave_a.size > 0
    ):
        return None
    n_width = max(int(cfg.likelihood.fixed_local_line_cache_n_width), 2)
    width_min = max(float(cfg.likelihood.fixed_local_line_cache_min_width_kms), 1.0e-6)
    width_max = max(float(cfg.likelihood.fixed_local_line_cache_max_width_kms), width_min * (1.0 + 1.0e-6))
    width_grid = np.geomspace(width_min, width_max, n_width).astype(float)
    log_width_grid = np.log(width_grid)
    line_wave = np.asarray(nebular_templates.line_wave_a, dtype=float)
    offsets = np.linspace(-3.0, 3.0, 9, dtype=float)
    cache_key = (
        tuple(np.round(line_wave, 8).tolist()),
        tuple(np.round(width_grid, 8).tolist()),
        float(redshift),
        float(luminosity_distance_m),
        tuple(float(f.effective_wavelength) for f in filters),
        tuple(tuple(np.round(np.asarray(f.wave, dtype=float), 8).tolist()) for f in filters),
        tuple(tuple(np.round(np.asarray(f.native_transmission, dtype=float), 12).tolist()) for f in filters),
        tuple(np.round(np.asarray(fixed_igm, dtype=float), 12).tolist()),
    )
    cached = _FIXED_LOCAL_NEBULAR_LINE_PROJECTION_CACHE.get(cache_key)
    if cached is not None:
        cached_log_width, profile_norm, attenuation_curve, projection_weight, rest_line_wave_grid = cached
        return FixedLocalNebularLineProjectionCacheJax(
            log_width_grid=jnp.asarray(cached_log_width, dtype=jnp.float64),
            profile_norm=jnp.asarray(profile_norm, dtype=jnp.float64),
            attenuation_curve=jnp.asarray(attenuation_curve, dtype=jnp.float64),
            projection_weight=jnp.asarray(projection_weight, dtype=jnp.float64),
            rest_line_wave=jnp.asarray(rest_line_wave_grid, dtype=jnp.float64),
        )

    n_lines = line_wave.size
    n_local = offsets.size
    n_filters = len(filters)
    profile_norm = np.empty((n_width, n_lines, n_local), dtype=float)
    attenuation_curve = np.empty_like(profile_norm)
    rest_line_wave_grid = np.empty_like(profile_norm)
    projection_weight = np.empty((n_width, n_filters, n_lines, n_local), dtype=float)
    distance_scale = 4.0 * np.pi * max(float(luminosity_distance_m), 1.0e-12) ** 2 * max(1.0 + float(redshift), 1.0e-8)
    fixed_igm = np.asarray(fixed_igm, dtype=float)
    rest_wave = np.geomspace(cfg.galaxy.rest_wave_min, cfg.galaxy.rest_wave_max, cfg.galaxy.n_wave).astype(float)

    for iw, width in enumerate(width_grid):
        fwhm_wave = np.maximum(line_wave * float(width) / 299792.458, 1.0e-8)
        sigma = fwhm_wave / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        rest_line_wave = np.maximum(line_wave[:, None] + offsets[None, :] * fwhm_wave[:, None], 1.0e-6)
        z = (rest_line_wave - line_wave[:, None]) / np.maximum(sigma[:, None], 1.0e-12)
        norm = 1.0 / np.maximum(sigma * np.sqrt(2.0 * np.pi), 1.0e-30)
        profile_norm[iw] = np.exp(-0.5 * z * z) * norm[:, None]
        attenuation_curve[iw] = _attenuation_curve_np(rest_line_wave, -1.2, -3.0, 1.2, 11000.0)
        rest_line_wave_grid[iw] = rest_line_wave
        igm_local = np.interp(rest_line_wave, rest_wave, fixed_igm, left=0.0, right=0.0)
        obs_line_wave = rest_line_wave * (1.0 + float(redshift))
        trap_weights = _trapezoid_weights_axis1(obs_line_wave)
        for ifilt, filt in enumerate(filters):
            filt_wave = np.asarray(filt.wave, dtype=float)
            filt_trans = np.clip(np.asarray(filt.native_transmission, dtype=float), 0.0, None)
            denom = max(float(np.trapezoid(filt_trans, filt_wave)), 1.0e-30)
            trans = np.interp(obs_line_wave, filt_wave, filt_trans, left=0.0, right=0.0)
            conv = 1.0e-10 / 299792458.0 * 1.0e29 * float(filt.effective_wavelength) ** 2
            projection_weight[iw, ifilt] = conv * trap_weights * trans * igm_local / denom / distance_scale

    _FIXED_LOCAL_NEBULAR_LINE_PROJECTION_CACHE[cache_key] = (log_width_grid, profile_norm, attenuation_curve, projection_weight, rest_line_wave_grid)
    return FixedLocalNebularLineProjectionCacheJax(
        log_width_grid=jnp.asarray(log_width_grid, dtype=jnp.float64),
        profile_norm=jnp.asarray(profile_norm, dtype=jnp.float64),
        attenuation_curve=jnp.asarray(attenuation_curve, dtype=jnp.float64),
        projection_weight=jnp.asarray(projection_weight, dtype=jnp.float64),
        rest_line_wave=jnp.asarray(rest_line_wave_grid, dtype=jnp.float64),
    )


def usable_spectral_pixels(spectrum) -> np.ndarray:
    """Boolean mask of a spectrum's pixels that enter the likelihood.

    Parameters
    ----------
    spectrum : SpectroscopyData
        One spectrum; its own ``mask`` is combined with finite, positive
        wavelengths and errors and finite fluxes.
    """
    wave = np.asarray(spectrum.wave_obs, dtype=float)
    flux = np.asarray(spectrum.fluxes, dtype=float)
    err = np.asarray(spectrum.errors, dtype=float)
    mask = np.asarray(spectrum.mask if spectrum.mask is not None else np.ones_like(wave, dtype=bool), dtype=bool)
    return mask & np.isfinite(wave) & np.isfinite(flux) & np.isfinite(err) & (wave > 0.0) & (err > 0.0)


def spectral_coverage_rest(spec_wave, spec_mask, redshift: float, margin_kms: float) -> tuple[float, float] | None:
    """Rest-frame (min, max) wavelength covered by usable spectral pixels, widened by a margin.

    Parameters
    ----------
    spec_wave : array_like
        Observed-frame pixel wavelengths in Angstrom.
    spec_mask : array_like of bool
        Usable pixels.
    redshift : float
        Source redshift.
    margin_kms : float
        Velocity margin added on both sides.
    """
    spec_wave = np.asarray(spec_wave, dtype=float)
    valid = np.asarray(spec_mask, dtype=bool) & np.isfinite(spec_wave) & (spec_wave > 0.0)
    if not np.any(valid):
        return None
    redshift = max(float(redshift), 0.0)
    margin = max(float(margin_kms), 0.0) / C_KMS
    rest_min = float(np.min(spec_wave[valid]) / (1.0 + redshift))
    rest_max = float(np.max(spec_wave[valid]) / (1.0 + redshift))
    return (rest_min * (1.0 - margin), rest_max * (1.0 + margin))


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
    effective_spatial_scale_arcsec = np.where(
        np.isfinite(aperture_diameter_arcsec) & (aperture_diameter_arcsec > 0.0),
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
    if cfg.observation.apply_mw_deredden and cfg.observation.ra is not None and cfg.observation.dec is not None:
        coord = SkyCoord(cfg.observation.ra * u.deg, cfg.observation.dec * u.deg)
        mw_ebv = float(_get_sfd_query()(coord))
        factors = np.array(
            [_mw_band_attenuation_factor(f.work_wave, f.transmission, mw_ebv) for f in loaded_filters],
            dtype=float,
        )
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
        igm_redshift_table_jax=igm_redshift_table_jax,
        spec_has_data=bool(spec_wave_obs.size > 0 and np.any(spec_mask)),
        spec_line_coverage_rest=np.asarray(spec_coverage if spec_coverage is not None else (np.nan, np.nan), dtype=float),
        spec_padding=np.asarray(spec_padding, dtype=bool),
        spec_line_coverage_grid=line_coverage_grid,
        spec_line_coverage_fraction=line_coverage_fraction,
        spec_line_amp_groups=spec_line_amp_groups,
    )
