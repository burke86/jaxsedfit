"""Gaussian emission-line profiles on a wavelength grid."""

from __future__ import annotations

import jax.numpy as jnp

from .constants import C_KMS


def _line_gaussians(wave, line_wave, line_lumin, width_kms):
    """Evaluate a summed Gaussian emission-line template with one shared width.

    Parameters
    ----------
    wave : jax.Array
        Rest-frame wavelengths in Angstrom, shape (n_wave,).
    line_wave : jax.Array
        Rest-frame line centre wavelengths in Angstrom, shape (n_lines,).
    line_lumin : jax.Array
        Per-line GRAHSP amplitudes in W/Angstrom (L_lambda-scaled), shape (n_lines,).
    width_kms : float or jax.Array
        Line FWHM in km/s shared by all lines.
    """
    fwhm_to_sigma_conversion = 1 / (2 * jnp.sqrt(2 * jnp.log(2)))
    width_wave = line_wave * (width_kms * 1000.0) / 299792458.0
    sigma = width_wave * fwhm_to_sigma_conversion
    z = (wave[:, None] - line_wave[None, :]) / jnp.maximum(sigma[None, :], 1e-12)
    norm = 5100.0 / jnp.sqrt(jnp.pi * sigma**2)
    return jnp.sum(line_lumin[None, :] * jnp.exp(-0.5 * z * z) * norm[None, :], axis=1)


def _flux_conserving_line_gaussians(wave, line_wave, line_lumin, width_kms):
    """Evaluate CIGALE-style nebular lines preserving integrated luminosity.

    Parameters
    ----------
    wave : jax.Array
        Rest-frame wavelengths in Angstrom, shape (n_wave,).
    line_wave : jax.Array
        Rest-frame line centre wavelengths in Angstrom, shape (n_lines,).
    line_lumin : jax.Array
        Integrated line luminosities in W, shape (n_lines,).
    width_kms : float or jax.Array
        Line FWHM in km/s shared by all lines.
    """
    fwhm_wave = jnp.maximum(line_wave * width_kms / C_KMS, 1.0e-8)
    sigma = fwhm_wave / (2.0 * jnp.sqrt(2.0 * jnp.log(2.0)))
    z = (wave[:, None] - line_wave[None, :]) / jnp.maximum(sigma[None, :], 1.0e-12)
    profile = jnp.exp(-0.5 * z * z) / jnp.maximum(sigma[None, :] * jnp.sqrt(2.0 * jnp.pi), 1.0e-30)
    return jnp.sum(line_lumin[None, :] * profile, axis=1)
