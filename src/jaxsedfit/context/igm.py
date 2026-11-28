"""Intergalactic-medium transmission caches."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ..config import FitConfig
from .util import _redshift_projection_grid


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
class IGMRedshiftTableJax:
    """IGM transmission tabulated on a uniform redshift grid, for rest wavelengths it affects."""
    z0: jnp.ndarray
    dz: jnp.ndarray
    columns: np.ndarray
    table: jnp.ndarray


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
