"""Dust attenuation curves, energy balance and host dust emission."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from ..context.build import ModelContext
from .constants import (
    CALZETTI_RV,
    GRAHSP_BIATTENUATION_BREAK_A,
    KRIEK_CONROY_BUMP_INTERCEPT,
    KRIEK_CONROY_BUMP_SLOPE,
    NOLL_B_WAVE_A,
    NOLL_BUMP_FWHM_A,
    NOLL_BUMP_WAVE_A,
    NOLL_V_WAVE_A,
)


def _attenuation_curve(wave_rest, opt_index, nir_index, norm, lam_break):
    """Return the broken power-law attenuation curve in magnitudes.

    Parameters
    ----------
    wave_rest : jax.Array
        Rest-frame wavelengths in Angstrom.
    opt_index : float
        Power-law index blueward of ``lam_break``.
    nir_index : float
        Power-law index redward of ``lam_break``.
    norm : float
        Curve value (mag per unit E(B-V)) at ``lam_break``.
    lam_break : float
        Break wavelength in Angstrom.
    """
    return norm * (wave_rest / lam_break) ** jnp.where(wave_rest < lam_break, opt_index, nir_index)


def _calzetti_k(wave_rest):
    """Return the Calzetti et al. (2000) starburst curve k(lambda) = A(lambda) / E(B-V).

    The published fit spans 0.12-2.2 micron. Shortward it is extended linearly in
    wavelength with the 0.12 micron slope, and longward as a power law with the
    2.2 micron logarithmic slope, so the curve is continuous and positive.
    """
    lam = jnp.clip(jnp.asarray(wave_rest, dtype=jnp.float64) / 1.0e4, 1.0e-3, None)

    def uv(x):
        return 2.659 * (-2.156 + 1.509 / x - 0.198 / x**2 + 0.011 / x**3) + CALZETTI_RV

    def ir(x):
        return 2.659 * (-1.857 + 1.040 / x) + CALZETTI_RV

    uv_slope_012 = 2.659 * (-1.509 / 0.12**2 + 0.396 / 0.12**3 - 0.033 / 0.12**4)
    ir_logslope_22 = -2.659 * 1.040 / 2.2 / ir(2.2)
    k_short = uv(0.12) + uv_slope_012 * (lam - 0.12)
    k_uv = uv(jnp.clip(lam, 0.12, 0.63))
    k_ir = ir(jnp.clip(lam, 0.63, 2.2))
    k_long = ir(2.2) * (jnp.maximum(lam, 2.2) / 2.2) ** ir_logslope_22
    k = jnp.where(lam < 0.12, k_short, jnp.where(lam < 0.63, k_uv, jnp.where(lam <= 2.2, k_ir, k_long)))
    return jnp.clip(k, 0.0, None)


def _noll2009_bump_strength(delta):
    """Return the 2175 A bump amplitude tied to the slope (Kriek & Conroy 2013)."""
    return jnp.clip(KRIEK_CONROY_BUMP_INTERCEPT + KRIEK_CONROY_BUMP_SLOPE * jnp.asarray(delta, dtype=jnp.float64), 0.0, None)


def _noll2009_attenuation_curve(wave_rest, delta):
    """Return the Noll et al. (2009) modified Calzetti curve per unit E(B-V).

    ``[k_Calzetti(lambda) + D(lambda; E_b)] (lambda / 5500 A)^delta`` with a Drude 2175 A
    bump of amplitude ``E_b = 0.85 - 1.9 delta`` (Kriek & Conroy 2013), renormalized so
    that A_B - A_V = 1: the sampled screen amplitude stays a B-V colour excess for any
    slope. ``delta = 0`` is Calzetti plus a Milky-Way-strength (E_b = 0.85) bump.
    """
    delta = jnp.asarray(delta, dtype=jnp.float64)
    bump_strength = _noll2009_bump_strength(delta)

    def raw(wave):
        wave = jnp.asarray(wave, dtype=jnp.float64)
        width_term = (wave * NOLL_BUMP_FWHM_A) ** 2
        drude = bump_strength * width_term / ((wave**2 - NOLL_BUMP_WAVE_A**2) ** 2 + width_term)
        return (_calzetti_k(wave) + drude) * (wave / NOLL_V_WAVE_A) ** delta

    colour_excess = raw(NOLL_B_WAVE_A) - raw(NOLL_V_WAVE_A)
    return raw(wave_rest) / colour_excess


class DustScreen(NamedTuple):
    """Foreground screens seen by one component when the galaxy curve is not GRAHSP's.

    ``ebv_host`` passes through the galaxy curve (Noll et al. 2009 with slope
    ``noll_delta``); ``ebv_nuclear`` is the AGN's own screen and keeps the GRAHSP
    curve. Line projectors also accept a bare E(B-V), which is the default
    single-curve case.
    """

    ebv_host: Any
    ebv_nuclear: Any
    noll_delta: Any


def _screen_magnitudes(screen, wave_rest, grahsp_curve=None):
    """Return the attenuation A(lambda) in magnitudes for a screen or a bare E(B-V).

    ``grahsp_curve`` is the GRAHSP curve already evaluated at ``wave_rest`` (cached
    paths precompute it); it is evaluated here when not supplied.
    """
    if grahsp_curve is None:
        grahsp_curve = _attenuation_curve(wave_rest, -1.2, -3.0, 1.2, GRAHSP_BIATTENUATION_BREAK_A)
    if not isinstance(screen, DustScreen):
        return jnp.asarray(screen, dtype=jnp.float64) * grahsp_curve
    host_curve = _noll2009_attenuation_curve(wave_rest, screen.noll_delta)
    return (
        jnp.asarray(screen.ebv_host, dtype=jnp.float64) * host_curve
        + jnp.asarray(screen.ebv_nuclear, dtype=jnp.float64) * grahsp_curve
    )


def _absorbed_line_luminosity(line_wave, line_lumin, ebv, opt_index, nir_index, norm, lam_break, noll_delta=None):
    """Return attenuation-absorbed energy from integrated narrow-line luminosities.

    With ``noll_delta`` the host screen uses the Noll et al. (2009) curve instead.
    """
    if noll_delta is None:
        curve = _attenuation_curve(line_wave, opt_index, nir_index, norm, lam_break)
    else:
        curve = _noll2009_attenuation_curve(line_wave, noll_delta)
    transmitted = 10 ** (jnp.asarray(ebv, dtype=jnp.float64) * curve / -2.5)
    return jnp.sum(jnp.asarray(line_lumin, dtype=jnp.float64) * (1.0 - transmitted))


def _apply_biattenuation(
    wave_rest, gal_spec, agn_spec, ebv_gal, ebv_agn, opt_index, nir_index, norm, lam_break, noll_delta=None
):
    """Apply differential attenuation to host and AGN components.

    The returned ``dust_luminosity`` is the host-galaxy luminosity absorbed by
    the galaxy attenuation curve. AGN light is attenuated separately, but its
    absorbed luminosity is not added to the host dust energy-balance budget.
    With ``noll_delta`` the host screen (seen by host and AGN light) uses the
    Noll et al. (2009) curve, and the AGN's own screen keeps the broken power law.

    Parameters
    ----------
    wave_rest : jax.Array
        Rest-frame wavelengths in Angstrom, shape (n_wave,).
    gal_spec : jax.Array
        Intrinsic host (stellar + nebular) L_lambda in W/Angstrom, shape (n_wave,).
    agn_spec : jax.Array
        Intrinsic attenuable AGN L_lambda in W/Angstrom, shape (n_wave,).
    ebv_gal : float or jax.Array
        Host-galaxy E(B-V) in magnitudes (also seen by the AGN).
    ebv_agn : float or jax.Array
        Additional nuclear AGN E(B-V) in magnitudes.
    opt_index : float
        Broken power-law index blueward of ``lam_break``.
    nir_index : float
        Broken power-law index redward of ``lam_break``.
    norm : float
        Broken power-law curve value at ``lam_break``.
    lam_break : float
        Break wavelength in Angstrom.
    noll_delta : float or jax.Array, optional
        Noll et al. (2009) slope ``delta`` for the host screen; None uses the broken
        power law for both screens.
    """
    curve = _attenuation_curve(wave_rest, opt_index, nir_index, norm, lam_break)
    if noll_delta is None:
        gal_att = gal_spec * 10 ** (ebv_gal * curve / -2.5)
        agn_att = agn_spec * 10 ** ((ebv_gal + ebv_agn) * curve / -2.5)
    else:
        host_mag = ebv_gal * _noll2009_attenuation_curve(wave_rest, noll_delta)
        gal_att = gal_spec * 10 ** (host_mag / -2.5)
        agn_att = agn_spec * 10 ** ((host_mag + ebv_agn * curve) / -2.5)
    host_absorbed = jnp.clip(gal_spec - gal_att, 0.0, None)
    dust_luminosity = jnp.clip(jnp.trapezoid(host_absorbed, wave_rest), 0.0, None)
    return gal_att, agn_att, host_absorbed, dust_luminosity


def _attenuation_transmitted_fraction(direct_attenuated, direct_intrinsic):
    """Return the attenuation-only transmitted fraction for direct components.

    This excludes re-emitted host dust and empirical torus emission so the
    attenuation model uncertainty is controlled only by components that pass
    through the attenuation curve.

    Parameters
    ----------
    direct_attenuated : jax.Array
        Attenuated direct (host + AGN) luminosity or flux.
    direct_intrinsic : jax.Array
        Unattenuated direct luminosity or flux, same shape.
    """
    return jnp.clip(
        direct_attenuated / jnp.maximum(direct_intrinsic, 1.0e-30),
        1.0e-4,
        1.0,
    )


def _band_transmitted_fraction(direct_attenuated_flux, direct_intrinsic_flux):
    """Return a dimensionless bandwise attenuated-to-intrinsic flux ratio."""
    attenuated = jnp.asarray(direct_attenuated_flux, dtype=jnp.float64)
    intrinsic = jnp.asarray(direct_intrinsic_flux, dtype=jnp.float64)
    ratio = attenuated / jnp.maximum(intrinsic, 1.0e-30)
    return jnp.where(intrinsic > 0.0, jnp.clip(ratio, 1.0e-4, 1.0), 1.0)


def _interp_dale_template(alpha, alpha_grid, dust_lumin_grid):
    """Interpolate the Dale 2014 host-dust grid in alpha.

    Parameters
    ----------
    alpha : float or jax.Array
        Dale (2014) alpha; clipped to the grid range.
    alpha_grid : jax.Array
        Tabulated alpha values, shape (n_alpha,).
    dust_lumin_grid : jax.Array
        Unit-luminosity dust templates, shape (n_alpha, n_wave).
    """
    alpha = jnp.clip(alpha, jnp.min(alpha_grid), jnp.max(alpha_grid))
    return jax.vmap(lambda row: jnp.interp(alpha, alpha_grid, row))(dust_lumin_grid.T)


def _host_dust_emission(context: ModelContext, dust_luminosity, dust_alpha):
    """Convert absorbed host luminosity into a Dale-template dust SED.

    Parameters
    ----------
    context : ModelContext
        Preloaded model context (data, templates, caches, and fit config).
    dust_luminosity : float or jax.Array
        Absorbed host luminosity re-emitted by dust, in W.
    dust_alpha : float or jax.Array
        Dale (2014) alpha selecting the template.
    """
    dust_template = _interp_dale_template(dust_alpha, context.dust_alpha_grid_jax, context.dust_lumin_rest_jax)
    dust_rest_native = jnp.clip(dust_luminosity, 0.0, None) * jnp.clip(dust_template, 0.0, None)
    return dust_rest_native


def _host_dl07_emission(context: ModelContext, dust_luminosity, dust_umin):
    """Return fixed-Prospector-shape DL07 emission with free ``U_min`` only."""
    u_grid = context.dl07_umin_grid_jax
    q_grid = context.dl07_qpah_grid_jax
    u = jnp.clip(dust_umin, u_grid[0], u_grid[-1])
    q = jnp.clip(jnp.asarray(2.5, dtype=jnp.float64), q_grid[0], q_grid[-1])
    iu = jnp.clip(jnp.searchsorted(u_grid, u) - 1, 0, u_grid.size - 2)
    iq = jnp.clip(jnp.searchsorted(q_grid, q) - 1, 0, q_grid.size - 2)
    fu = (u - u_grid[iu]) / (u_grid[iu + 1] - u_grid[iu])
    fq = (q - q_grid[iq]) / (q_grid[iq + 1] - q_grid[iq])

    def bilinear(grid):
        return (
            (1.0 - fq) * (1.0 - fu) * grid[iq, iu]
            + (1.0 - fq) * fu * grid[iq, iu + 1]
            + fq * (1.0 - fu) * grid[iq + 1, iu]
            + fq * fu * grid[iq + 1, iu + 1]
        )

    # FSPS/Prospector DL07 constants: alpha=2, Umax=1e6, gamma=0.01,
    # qPAH=2.5%. Gamma is a dust-mass fraction, so restore the relative
    # luminosity per mass of the power-law-heated component (DL07 Eq. 33).
    umax = jnp.asarray(1.0e6, dtype=jnp.float64)
    gamma = jnp.asarray(0.01, dtype=jnp.float64)
    pdr_weight = umax * jnp.log(umax / u) / (umax - u)
    shape = (1.0 - gamma) * bilinear(context.dl07_single_u_rest_jax)
    shape = shape + gamma * pdr_weight * bilinear(context.dl07_powerlaw_rest_jax)
    c_angstrom_s = jnp.asarray(2.99792458e18, dtype=jnp.float64)
    wave = context.rest_wave_jax
    frequency = c_angstrom_s / wave
    shape_lnu = shape * wave**2 / c_angstrom_s
    norm = -jnp.trapezoid(shape_lnu, frequency)
    scaled_lnu = jnp.clip(dust_luminosity, 0.0, None) * shape_lnu / norm
    return jnp.where(
        norm > 0.0,
        jnp.clip(scaled_lnu * c_angstrom_s / wave**2, 0.0, None),
        jnp.zeros_like(shape),
    )
