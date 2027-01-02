"""CIGALE nebular templates and their fixed line-profile caches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import jax.numpy as jnp
import numpy as np

from ..config import FitConfig
from ..data.filters import (
    _package_resource_path,
)
from .bandpasses import LoadedFilter, _attenuation_curve_np, _uniform_filter_grids, _uniform_line_transmission
from .util import _trapezoid_weights_axis1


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
class FixedLocalNebularLineProjectionCacheJax:
    """Fixed-z local nebular line projection terms tabulated over line width."""
    log_width_grid: jnp.ndarray
    profile_norm: jnp.ndarray
    attenuation_curve: jnp.ndarray
    projection_weight: jnp.ndarray
    rest_line_wave: jnp.ndarray
_NEBULAR_TEMPLATE_CACHE: dict[str, NebularTemplatesJax] = {}
_NEBULAR_REST_TEMPLATE_CACHE: dict[tuple[Any, ...], tuple[np.ndarray | None, np.ndarray]] = {}
_FIXED_NEBULAR_LINE_PROFILE_CACHE: dict[tuple[Any, ...], np.ndarray] = {}
_FIXED_LOCAL_NEBULAR_LINE_PROJECTION_CACHE: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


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

    grids = _uniform_filter_grids(filters) if n_filters else None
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
        if grids is None:
            continue
        transmissions = _uniform_line_transmission(obs_line_wave, *grids, xp=np)
        for ifilt, filt in enumerate(filters):
            filt_wave = np.asarray(filt.wave, dtype=float)
            filt_trans = np.clip(np.asarray(filt.native_transmission, dtype=float), 0.0, None)
            denom = max(float(np.trapezoid(filt_trans, filt_wave)), 1.0e-30)
            trans = transmissions[ifilt]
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
