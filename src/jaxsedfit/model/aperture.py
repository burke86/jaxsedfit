"""Host-light capture by the photometric and spectral apertures."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np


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


# Number of continued-fraction levels for exp(a) E1(a) at a >= 1. Sixty levels
# reach float64 round-off at a = 1, the slowest-converging point.
_E1_CF_DEPTH = 60
# Number of terms of the convergent E1 power series used at a < 1.
_E1_SERIES_TERMS = 24
_EULER_GAMMA = 0.5772156649015329


def gaussian_psf_fit_response(a):
    """Host fraction recovered by a Gaussian PSF fit, ``1 - a exp(a) E1(a)``.

    For the host profile ``I(r) = (1 + r**2 / R**2)**-2 / (pi R**2)`` and a
    centered Gaussian PSF of width ``sigma`` fitted under uniform pixel noise,
    the recovered fraction of the host flux is
    ``P = int_0^inf exp(-a x) / (1 + x)**2 dx = 1 - a exp(a) E1(a)`` with
    ``a = R**2 / (4 sigma**2)``. ``P -> 1`` as ``a -> 0`` and
    ``P -> 1/a - 2/a**2`` as ``a -> inf``.

    Below ``a = 1`` the E1 power series is used; above, the continued fraction
    ``exp(a) E1(a) = 1 / (a + 1 - 1**2 / (a + 3 - 2**2 / (a + 5 - ...)))``
    evaluated at a fixed depth, written so that ``P`` is formed without
    cancellation. Both branches only see inputs inside their own range, so the
    value and the gradient stay finite for every positive ``a``.

    Parameters
    ----------
    a : float or jax.Array
        Dimensionless ratio ``R**2 / (4 sigma**2)``, positive.
    """
    a = jnp.asarray(a)
    tiny = jnp.asarray(1.0e-30, dtype=a.dtype)
    one = jnp.asarray(1.0, dtype=a.dtype)
    a = jnp.maximum(a, tiny)

    # a < 1: E1(a) = -gamma - ln a - sum_k (-a)**k / (k k!).
    small = a < one
    a_s = jnp.where(small, a, one)
    term = -a_s
    series = term
    for k in range(2, _E1_SERIES_TERMS + 1):
        term = term * (-a_s) * (k - 1) / (k * k)
        series = series + term
    e1_small = -_EULER_GAMMA - jnp.log(a_s) - series
    p_small = 1.0 - a_s * jnp.exp(a_s) * e1_small

    # a >= 1: P = 1 - a / (a + 1 - t) = (1 - t) / (a + 1 - t).
    a_c = jnp.where(small, one, a)
    t = jnp.zeros_like(a_c)
    for n in range(_E1_CF_DEPTH, 0, -1):
        t = (n * n) / (a_c + 2.0 * n + 1.0 - t)
    p_large = (1.0 - t) / (a_c + 1.0 - t)

    return jnp.where(small, p_small, p_large)


def _gaussian_psf_fit_capture_fraction(effective_radius_arcsec, host_size_arcsec):
    """Gaussian PSF-fitting host response on the effective-radius coordinate.

    ``effective_radius_arcsec`` is the ``sqrt(2) * sigma`` radius stored in the
    context for PSF photometry, so ``a = R**2 / (4 sigma**2) =
    R**2 / (2 r_eff**2)``. Radius clipping and the invalid-radius convention
    (total capture) follow :func:`_host_capture_fraction`.

    Parameters
    ----------
    effective_radius_arcsec : float or jax.Array
        Gaussian-PSF effective radius ``sqrt(2) * sigma`` in arcseconds.
    host_size_arcsec : float or jax.Array
        Host turnover radius ``R`` in arcseconds.
    """
    effective_radius_arcsec = jnp.asarray(effective_radius_arcsec, dtype=jnp.float64)
    valid = jnp.isfinite(effective_radius_arcsec) & (effective_radius_arcsec > 0.0)
    host_size_arcsec = jnp.maximum(jnp.asarray(host_size_arcsec, dtype=jnp.float64), 1.0e-3)
    safe_radius = jnp.where(valid, jnp.clip(effective_radius_arcsec, 1.0e-3, 1.0e6), host_size_arcsec)
    frac = gaussian_psf_fit_response(host_size_arcsec**2 / (2.0 * safe_radius**2))
    return jnp.where(valid, frac, 1.0)


def _plummer_quadrature():
    # A Plummer profile is a mixture of Gaussians with variance R²/(2t),
    # t ~ Exp(1). Map the half-line to (0, 1) and resolve compact hosts near t=0.
    nodes, weights = np.polynomial.legendre.leggauss(96)
    v = (nodes + 1.0) / 2.0
    t = v**4 / (1.0 - v**4)
    return t, weights * 2.0 * v**3 * np.exp(-t) / (1.0 - v**4)**2


_PLUMMER_T, _PLUMMER_WEIGHTS = _plummer_quadrature()


def _aperture_contrast_mjy(host_size_arcsec, observed_host_mjy, measurement):
    """Predict the difference after the point source cancels in both measurements."""
    radius2 = (0.5 * measurement.diameter_arcsec)**2
    c = measurement.point_source_fraction
    # The aperture image may have been smoothed independently of the PSF fit.
    sigma2 = -radius2 / (2.0 * jnp.log1p(-c))
    exponent = -radius2 * _PLUMMER_T / (host_size_arcsec**2 + 2.0 * sigma2 * _PLUMMER_T)
    aperture = -jnp.expm1(exponent) @ _PLUMMER_WEIGHTS
    psf = _gaussian_psf_fit_capture_fraction(measurement.psf_fwhm_arcsec * jnp.sqrt(2.0) / 2.354820045, host_size_arcsec)
    return observed_host_mjy * (aperture / c - psf)
