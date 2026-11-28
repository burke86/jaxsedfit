"""Host-light capture by the photometric and spectral apertures."""

from __future__ import annotations

import jax.numpy as jnp


def _apply_extended_capture(total_flux, extended_flux, capture_fraction):
    """Return total flux after aperture capture of extended components only.

    Parameters
    ----------
    total_flux : jax.Array
        Total model band fluxes in mJy, shape (n_filters,).
    extended_flux : jax.Array
        Extended-component part of ``total_flux`` in mJy.
    capture_fraction : float or jax.Array
        Captured fraction of the extended light, in [0, 1].
    """
    total_flux = jnp.asarray(total_flux, dtype=jnp.float64)
    extended_flux = jnp.asarray(extended_flux, dtype=jnp.float64)
    capture_fraction = jnp.asarray(capture_fraction, dtype=jnp.float64)
    return total_flux - extended_flux + capture_fraction * extended_flux


def _host_capture_fraction(effective_radius_arcsec, host_size_arcsec):
    """Map an effective measurement radius to the captured host-light fraction.

    The fixed-slope relation ``r_eff**2 / (r_eff**2 + r_host**2)`` uses one
    inferred host-size parameter. Aperture radii and Gaussian-PSF effective
    radii are converted to this common coordinate while building the context.
    Invalid radii represent measurements without usable spatial metadata and
    therefore default to total capture.

    Parameters
    ----------
    effective_radius_arcsec : float or jax.Array
        Effective measurement radius in arcseconds.
    host_size_arcsec : float or jax.Array
        Host turnover radius in arcseconds (the 50-percent capture radius).
    """
    effective_radius_arcsec = jnp.asarray(effective_radius_arcsec, dtype=jnp.float64)
    valid = jnp.isfinite(effective_radius_arcsec) & (effective_radius_arcsec > 0.0)
    host_size_arcsec = jnp.maximum(jnp.asarray(host_size_arcsec, dtype=jnp.float64), 1.0e-3)
    safe_radius = jnp.where(valid, jnp.clip(effective_radius_arcsec, 1.0e-3, 1.0e6), host_size_arcsec)
    frac = safe_radius**2 / (safe_radius**2 + host_size_arcsec**2)
    return jnp.where(valid, frac, 1.0)
