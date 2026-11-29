"""SSP libraries and the precomputed host-galaxy SSP basis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

from .util import _array_content_key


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
_SSP_DATA_CACHE: dict[str, SSPData] = {}
# Keyed by the rest-frame grid, which differs for every spectrum (about 35 MB per
# entry), so only the most recently used grids are kept (dicts keep insertion order).
_HOST_BASIS_CACHE: dict[tuple[Any, ...], HostBasis] = {}
_HOST_BASIS_CACHE_SIZE = 8


def _load_ssp_templates(dsps_ssp_fn: str):
    """Load DSPS SSP templates from the configured HDF5 file.

    Parameters
    ----------
    dsps_ssp_fn : str
        Path to the DSPS SSP template HDF5 file.
    """
    from dsps import load_ssp_templates

    return load_ssp_templates(fn=dsps_ssp_fn)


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
