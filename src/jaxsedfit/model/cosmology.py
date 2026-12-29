"""Flat Lambda-CDM distances and ages in JAX."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from astropy import constants as const, units as u
from astropy.cosmology import Planck18

from .constants import C_KMS, MPC_TO_M


# Fixed Gauss-Legendre nodes allow differentiation through the sampled redshift.
_PLANCK_NODES, _PLANCK_WEIGHTS = np.polynomial.legendre.leggauss(64)
_PLANCK_NEUTRINO_Y = Planck18.m_nu.to_value(u.eV) / (
    const.k_B.to_value(u.eV / u.K) * Planck18.Tnu0.to_value(u.K)
)


def _planck18_arcsec_per_kpc_jax(redshift):
    """Planck18 proper angular scale in arcsec/kpc at strictly positive z.

    Includes photon and massive-neutrino energy density, using the same
    Komatsu et al. (2011) neutrino approximation as Astropy Planck18.
    The fixed cosmology is independent of the user's SED distance settings.
    """
    z = jnp.asarray(redshift, dtype=jnp.float64)
    z_grid = z[..., None] * (1.0 + jnp.asarray(_PLANCK_NODES)) / 2.0
    one_plus_z = 1.0 + z_grid
    neutrino_y = jnp.asarray(_PLANCK_NEUTRINO_Y) / one_plus_z[..., None]
    neutrino_relative = (
        0.22710731766
        * float(Planck18.Neff / len(_PLANCK_NEUTRINO_Y))
        * jnp.sum((1.0 + (0.3173 * neutrino_y) ** 1.83) ** 0.54644808743, axis=-1)
    )
    e_squared = (
        float(Planck18.Om0) * one_plus_z**3
        + float(Planck18.Ogamma0) * (1.0 + neutrino_relative) * one_plus_z**4
        + float(Planck18.Ode0)
    )
    comoving_mpc = (
        C_KMS / Planck18.H0.to_value(u.km / u.s / u.Mpc)
        * z / 2.0
        * jnp.sum(jnp.asarray(_PLANCK_WEIGHTS) / jnp.sqrt(e_squared), axis=-1)
    )
    angular_diameter_kpc = 1000.0 * comoving_mpc / (1.0 + z)
    return (180.0 * 3600.0 / jnp.pi) / angular_diameter_kpc


def _flat_lcdm_luminosity_distance_m_jax(redshift, h0: float, om0: float):
    """Flat-LCDM luminosity distance by trapezoid integration (matches astropy to ~1e-5).

    Parameters
    ----------
    redshift : float or jax.Array
        Redshift(s); negative values are clipped to zero.
    h0 : float
        Hubble constant in km/s/Mpc.
    om0 : float
        Present-day matter density parameter.
    """
    z = jnp.maximum(jnp.asarray(redshift, dtype=jnp.float64), 0.0)
    grid = jnp.linspace(0.0, 1.0, 256, dtype=jnp.float64)
    z_grid = z[..., None] * grid
    e_z = jnp.sqrt(float(om0) * (1.0 + z_grid) ** 3 + (1.0 - float(om0)))
    integrand = 1.0 / jnp.maximum(e_z, 1.0e-30)
    dt = 1.0 / (grid.size - 1)
    integral_unit = dt * (
        0.5 * integrand[..., 0] + jnp.sum(integrand[..., 1:-1], axis=-1) + 0.5 * integrand[..., -1]
    )
    comoving_mpc = (C_KMS / float(h0)) * z * integral_unit
    return (1.0 + z) * comoving_mpc * MPC_TO_M


def _luminosity_distance_m_jax(redshift, h0: float, om0: float):
    """Return luminosity distance in meters using a JAX-native flat LCDM path.

    Parameters
    ----------
    redshift : float or jax.Array
        Redshift(s); scalar input returns a scalar.
    h0 : float
        Hubble constant in km/s/Mpc.
    om0 : float
        Present-day matter density parameter.
    """
    # jax_cosmo is not used here: its tabulated background is biased by ~2% at z~0.001
    # and disagrees with the astropy distances used by the fixed-redshift caches.
    redshift = jnp.asarray(redshift, dtype=jnp.float64)
    scalar_input = redshift.ndim == 0
    d_l_m = _flat_lcdm_luminosity_distance_m_jax(redshift, h0, om0)
    return jnp.reshape(d_l_m, ()) if scalar_input else d_l_m


def _flat_lcdm_age_gyr_jax(redshift, h0: float, om0: float):
    """Return the cosmic age for a flat matter-plus-Lambda cosmology."""
    z = jnp.maximum(jnp.asarray(redshift, dtype=jnp.float64), 0.0)
    omega_m = jnp.clip(jnp.asarray(om0, dtype=jnp.float64), 1.0e-8, 1.0 - 1.0e-8)
    omega_l = 1.0 - omega_m
    hubble_time_gyr = 977.7922216807892 / jnp.asarray(h0, dtype=jnp.float64)
    argument = jnp.sqrt(omega_l / omega_m) / (1.0 + z) ** 1.5
    return (
        2.0
        * hubble_time_gyr
        / (3.0 * jnp.sqrt(omega_l))
        * jnp.arcsinh(argument)
    )
