"""Public wrappers for building the host-galaxy SSP basis and evaluating host states
outside a fit.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

from .stellar import _build_host_state, _host_rest_on_basis
from ..context.ssp import HostBasisJax, _build_host_basis, _build_host_basis_jax, load_cached_ssp_data


def build_host_basis_jax(
    rest_wave: np.ndarray,
    *,
    dsps_ssp_fn: str = "tempdata.h5",
    ssp_imf: str = "kroupa_2001",
    t_obs_gyr: float,
    sfh_n_steps: int = 64,
    sfh_t_min_gyr: float = 0.01,
) -> HostBasisJax:
    """Build the JAXSEDFit physical SSP host basis on a rest-frame grid.

    The returned basis preserves the DSPS physical SSP luminosity and mass
    normalization used by JAXSEDFit. It is intended for reuse by spectral
    fitting code that needs host-galaxy SFH parity with JAXSEDFit.

    Parameters
    ----------
    rest_wave : numpy.ndarray
        Rest-frame wavelength grid in Angstrom, 1D with at least 2 samples.
    dsps_ssp_fn : str
        Path to the DSPS SSP template HDF5 file.
    ssp_imf : str
        IMF provenance of the SSP library. Selects the surviving-mass calibration
        unless the SSP file has its own ``ssp_surviving_mstar`` table.
    t_obs_gyr : float
        Age of the universe at the source redshift in Gyr; upper end of the SFH time grid.
    sfh_n_steps : int
        Number of log-spaced cosmic-time steps in the SFH table ``gal_t_table``.
    sfh_t_min_gyr : float
        Earliest SFH table time in Gyr (floored at 1e-3).
    """
    rest_wave = np.asarray(rest_wave, dtype=float)
    if rest_wave.ndim != 1 or rest_wave.size < 2:
        raise ValueError("rest_wave must be a one-dimensional wavelength grid.")
    ssp_data = load_cached_ssp_data(dsps_ssp_fn)
    gal_t_table = np.geomspace(
        max(float(sfh_t_min_gyr), 1e-3),
        max(float(t_obs_gyr), float(sfh_t_min_gyr) * 1.01),
        int(sfh_n_steps),
    )
    host_basis = _build_host_basis(rest_wave, ssp_data, ssp_imf)
    return _build_host_basis_jax(ssp_data, host_basis, gal_t_table)


def build_host_state(
    host_basis_jax: HostBasisJax,
    prior_config: dict[str, Any],
    *,
    host_sfh_model: str = "delayed",
    t_obs_gyr: float,
    redshift: float = 0.0,
    sfh_t_min_gyr: float = 0.01,
    tau_host_prior_scale: float = 0.5,
    ssp_metallicity_coordinate: str = "absolute_log10_z",
    ssp_solar_metallicity: float = 0.019,
    stellar_metallicity: float = 0.019,
    stellar_metallicity_scatter: float = 0.0,
    full_output: bool = True,
) -> dict[str, Any]:
    """Sample/build the JAXSEDFit physical host state from a host basis.

    This is a lightweight public wrapper around the same delayed-tau and
    Diffstar host implementation used internally by JAXSEDFit. The returned
    state contains the physical SSP weights, host rest-frame luminosity SED,
    stellar mass, surviving mass fraction, SFH diagnostics, and metallicity
    diagnostics produced by the underlying JAXSEDFit host model.

    Parameters
    ----------
    host_basis_jax : HostBasisJax
        Host SSP basis, e.g. from :func:`build_host_basis_jax`.
    prior_config : dict[str, Any]
        Flat model prior mapping (as from ``PriorConfig.to_mapping()``) used to sample host parameters.
    host_sfh_model : str
        Host SFH model name: ``'delayed'``, ``'delayed_burst'`` or ``'diffstar'``.
    t_obs_gyr : float
        Age of the universe at the source redshift in Gyr.
    redshift : float
        Source redshift.
    sfh_t_min_gyr : float
        Earliest SFH time in Gyr.
    tau_host_prior_scale : float
        Scale of the default delayed-tau e-folding time prior.
    ssp_metallicity_coordinate : str
        Coordinate used by ``host_basis_jax.ssp_lgmet``.
    ssp_solar_metallicity : float
        Absolute solar metallicity used for coordinate conversion.
    stellar_metallicity : float
        Fixed absolute stellar metallicity used when no metallicity prior is supplied.
    stellar_metallicity_scatter : float
        Fixed stellar metallicity dispersion in dex when no scatter prior is supplied.
    full_output : bool
        If True, also return SFH/SMH histories and other diagnostics; otherwise only the core state.
    """
    galaxy = SimpleNamespace(
        host_sfh_model=str(host_sfh_model),
        sfh_t_min_gyr=float(sfh_t_min_gyr),
        tau_host_prior_scale=float(tau_host_prior_scale),
        ssp_metallicity_coordinate=str(ssp_metallicity_coordinate),
        ssp_solar_metallicity=float(ssp_solar_metallicity),
        stellar_metallicity=float(stellar_metallicity),
        stellar_metallicity_scatter=float(stellar_metallicity_scatter),
    )
    # Redshift and age stay unconverted so batched fits can trace them per object.
    observation = SimpleNamespace(redshift=redshift)
    context = SimpleNamespace(
        host_basis_jax=host_basis_jax,
        t_obs_gyr=t_obs_gyr,
        fit_config=SimpleNamespace(galaxy=galaxy, observation=observation, fits_quasar_host=False),
    )
    return _build_host_state(context, prior_config, full_output=full_output)


def host_rest_on_basis(host_state: dict[str, Any], host_basis_jax: HostBasisJax):
    """Evaluate a sampled JAXSEDFit host state on a compatible host basis.

    Parameters
    ----------
    host_state : dict[str, Any]
        Host state from :func:`build_host_state` (needs ``formed_mass`` and ``host_ssp_weights``).
    host_basis_jax : HostBasisJax
        Host basis with the same SSP metallicity/age grid as ``host_state``; its wavelength grid sets the output.
    """
    return _host_rest_on_basis(host_state, host_basis_jax)


__all__ = [
    "HostBasisJax",
    "build_host_basis_jax",
    "build_host_state",
    "host_rest_on_basis",
]
