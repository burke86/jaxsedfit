"""AGN and dust-emission templates loaded from the package resources."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..config import FEII_DESI_NMF_BASIS_NAME, FitConfig, _check_feii_template_name, validate_feii_basis
from ..data.filters import (
    _package_resource_path,
)
from .util import _array_content_key, _inline_wavelengths_to_angstrom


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
_REST_TEMPLATE_CACHE: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]] = {}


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
