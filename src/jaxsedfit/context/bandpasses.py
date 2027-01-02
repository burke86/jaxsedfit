"""Filter curves on the observed grid, packed projections, Milky Way extinction and redshift projection caches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import extinction
import jax.numpy as jnp
import numpy as np
from astropy import units as u
from astropy.cosmology import FlatLambdaCDM
from dustmaps.sfd import SFDQuery

from ..config import FilterCurve, FitConfig
from ..data.filters import (
    filter_effective_wavelength,
    load_filter_curve,
    normalize_filter_curve,
    resolve_filter_name,
    vendored_filter_registry,
)
from .igm import IGMCacheJax, _build_fixed_igm_jax
from .templates import LoadedTemplates
from .util import (
    _array_content_key,
    _as_angstrom_values,
    _redshift_projection_grid,
    _scalar_angstrom_value,
    _trapezoid_weights,
    _trapezoid_weights_axis1,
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


_SFD_QUERY_CACHE: dict[str, Any] = {}
_FILTER_RESPONSE_CACHE: dict[tuple[Any, ...], list[Any]] = {}
_REDSHIFT_PROJECTION_CACHE: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
_FIXED_LOCAL_LINE_PROJECTION_CACHE: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
_FILTER_MAX_OUTSIDE_FRACTION = 0.01


def _get_sfd_query():
    """Return a cached dustmaps SFDQuery instance."""
    cache_key = "default"
    if cache_key not in _SFD_QUERY_CACHE:
        _SFD_QUERY_CACHE[cache_key] = SFDQuery()
    return _SFD_QUERY_CACHE[cache_key]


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
    so local line quadrature smooths the native curve directly. Otherwise the step is an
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


_LINE_KERNEL_RADIUS = 0.125


def _rounded_filter_knot(table, idx, last, delta, half_width, left_step, right_step, *, xp):
    """Integrate a triangular kernel over the two segments meeting at idx."""
    peak = xp.take_along_axis(table, idx, axis=1)
    left = xp.take_along_axis(table, xp.maximum(idx - 1, 0), axis=1)
    right = xp.take_along_axis(table, xp.minimum(idx + 1, last), axis=1)

    # For distance d from the knot, the triangle's mass across the knot
    # is q²/2 and its first moment about that knot is h q³/6.
    positive = delta >= 0.0
    q = xp.maximum(1.0 - xp.abs(delta) / half_width, 0.0)
    tail = 0.5 * q * q
    moment = tail * q * (half_width / 3.0)
    right_mass = xp.where(positive, 1.0 - tail, tail)
    left_weight = (moment - xp.where(positive, 0.0, delta)) / left_step
    right_weight = (moment + xp.where(positive, delta, 0.0)) / right_step
    trans = (
        xp.where(idx > 0, peak * (1.0 - right_mass) + (left - peak) * left_weight, 0.0)
        + xp.where(idx < last, peak * right_mass + (right - peak) * right_weight, 0.0)
    )
    return trans


def _uniform_line_transmission(obs_wave, wave0, dwave, last_index, table, *, xp):
    """Use the same smoothed passbands in NumPy cache construction and JAX fits."""
    last = last_index[:, None].astype(xp.int32)
    pos = (obs_wave.reshape(1, -1) - wave0[:, None]) / dwave[:, None]
    idx = xp.clip(xp.round(pos), 0, last).astype(xp.int32)
    trans = _rounded_filter_knot(table, idx, last, pos - idx, _LINE_KERNEL_RADIUS, 1.0, 1.0, xp=xp)
    return trans.reshape((table.shape[0],) + obs_wave.shape)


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

    grids = _uniform_filter_grids(filters) if n_filters else None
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

    _FIXED_LOCAL_LINE_PROJECTION_CACHE[cache_key] = (log_width_grid, profile_norm, attenuation_curve, projection_weight, rest_line_wave_grid)
    return FixedLocalLineProjectionCacheJax(
        log_width_grid=jnp.asarray(log_width_grid, dtype=jnp.float64),
        profile_norm=jnp.asarray(profile_norm, dtype=jnp.float64),
        attenuation_curve=jnp.asarray(attenuation_curve, dtype=jnp.float64),
        projection_weight=jnp.asarray(projection_weight, dtype=jnp.float64),
        rest_line_wave=jnp.asarray(rest_line_wave_grid, dtype=jnp.float64),
    )
