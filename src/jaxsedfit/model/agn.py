"""AGN continuum, torus, Fe II and Balmer-continuum components."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist

from ..context.build import ModelContext
from ..spectral.balmer import (
    CASE_B_HGAMMA_TO_HBETA,
    balmer_continuum,
    balmer_level,
    balmer_series_plan,
    continuum_tied_series_anchor,
    render_balmer_series,
)
from ..spectral.velocity import shift_and_broaden_lnlam as _fourier_shift_and_broaden_lnlam
from .constants import C_KMS, C_MS, GRAHSP_TORUS_NORM_A, NATIVE_BALMER_SERIES_SCALE, _FWHM_TO_SIGMA
from .utils import _bool_to_jnp, _np_to_jnp


def _shift_and_broaden_single_spectrum_lnlam(lnwave, spectrum, v_kms, sigma_kms):
    """Apply a velocity shift and Gaussian broadening in log-wavelength space.

    Parameters
    ----------
    lnwave : jax.Array
        Natural-log wavelength grid (Angstrom), shape (n_pix,).
    spectrum : jax.Array
        Spectrum sampled on ``lnwave``, shape (n_pix,).
    v_kms : float or jax.Array
        Velocity shift in km/s.
    sigma_kms : float or jax.Array
        Gaussian velocity dispersion in km/s.
    """
    return _fourier_shift_and_broaden_lnlam(
        lnwave,
        spectrum,
        v_kms,
        sigma_kms,
    )


def _powerlaw_jax(wave, norm, lam1, lam2, x0, xbrk, bend_width, cutoff):
    """Evaluate the bent AGN disk power-law continuum.

    Parameters
    ----------
    wave : jax.Array
        Rest-frame wavelengths in Angstrom, shape (n_wave,).
    norm : float or jax.Array
        L_lambda at the pivot ``x0`` in W/Angstrom.
    lam1 : float or jax.Array
        Power-law index blueward of the bend (GRAHSP ``uv_slope``).
    lam2 : float or jax.Array
        Power-law index redward of the bend (GRAHSP ``pl_slope``).
    x0 : float
        Pivot wavelength in Angstrom (5100 in the model).
    xbrk : float or jax.Array
        Bend wavelength in Angstrom.
    bend_width : float or jax.Array
        Bend smoothness parameter (larger is smoother).
    cutoff : float or jax.Array
        Long-wavelength exponential cutoff in Angstrom; disabled if <= 0.
    """
    expo = 1.0 / jnp.maximum(bend_width, 1e-6)
    lamaddexpo = (lam1 + lam2 + 2.0) / 2.0
    lamsubexpo = (lam2 - lam1) / 2.0 * jnp.maximum(bend_width, 1e-6)
    xpivratio = x0 / xbrk
    divisor = 1.0 / (xpivratio**expo + xpivratio**-expo)
    xratio = wave / xbrk
    bbb = norm * (wave / x0) ** lamaddexpo * ((xratio**expo + xratio**-expo) * divisor) ** lamsubexpo * (x0 / wave)
    cutoff_factor = -jnp.expm1(-(jnp.maximum(cutoff, 0.0) / wave))
    return jnp.where(cutoff > 0.0, bbb * cutoff_factor, bbb)


def _torus_component(wave, fcov, si, cool_lam, cool_width, hot_lam, hot_width, hot_fcov, si_ratio, si_em_lam, si_abs_lam, si_em_width, si_abs_width, l_agn):
    """Evaluate the empirical torus component on the rest-frame wavelength grid.

    The torus luminosity follows the GRAHSP-style empirical normalization from
    the AGN luminosity and covering factor proxy. It is not computed from the
    luminosity absorbed by the AGN attenuation curve.

    Parameters
    ----------
    wave : jax.Array
        Rest-frame wavelengths in Angstrom, shape (n_wave,).
    fcov : float or jax.Array
        Torus covering-factor proxy scaling the torus luminosity.
    si : float or jax.Array
        Signed latent controlling the silicate modulation. Positive values
        produce emission near ``si_em_lam`` and negative values produce
        absorption; a hyperbolic-tangent transform bounds the fractional
        modulation so the total torus spectrum remains strictly positive.
    cool_lam : float or jax.Array
        Cool-dust peak wavelength in micron.
    cool_width : float or jax.Array
        Cool-dust log-normal width in dex of wavelength.
    hot_lam : float or jax.Array
        Hot-dust peak wavelength in micron.
    hot_width : float or jax.Array
        Hot-dust log-normal width in dex of wavelength.
    hot_fcov : float or jax.Array
        Hot-to-cool dust amplitude ratio.
    si_ratio : float
        Silicate absorption-to-emission profile amplitude ratio.
    si_em_lam : float
        Silicate emission centre in Angstrom.
    si_abs_lam : float
        Silicate absorption centre in Angstrom.
    si_em_width : float
        Silicate emission Gaussian sigma in Angstrom.
    si_abs_width : float
        Silicate absorption Gaussian sigma in Angstrom.
    l_agn : float or jax.Array
        AGN lambda L_lambda at 5100 Angstrom in W.
    """
    log_cool = jnp.log10(cool_lam)
    log_hot = jnp.log10(hot_lam)

    def dust_profile(wave_a):
        log_wave_um = jnp.log10(wave_a / 10000.0)
        cool = jnp.exp(-((log_wave_um - log_cool) / cool_width) ** 2)
        hot = hot_fcov * 10 ** (log_cool - log_hot) * jnp.exp(-((log_wave_um - log_hot) / hot_width) ** 2)
        return cool + hot

    total = dust_profile(wave)
    # Normalize at the reference wavelength itself, not at the grid point nearest to it: the
    # spectral-pixel grid stops in the optical, where the nearest point is the reddest pixel.
    total_ref = dust_profile(jnp.asarray(GRAHSP_TORUS_NORM_A, dtype=jnp.result_type(wave)))
    l_torus = 2.5 * l_agn * fcov
    torus = l_torus / GRAHSP_TORUS_NORM_A * total / jnp.maximum(total_ref, 1e-30)
    si_profile = jnp.exp(-0.5 * ((wave - si_em_lam) / si_em_width) ** 2) - si_ratio * jnp.exp(
        -0.5 * ((wave - si_abs_lam) / si_abs_width) ** 2
    )
    # Keep a small positive margin even when tanh saturates numerically at one.
    # Unlike clipping the additive feature at -torus, this transformation is
    # smooth everywhere and therefore well behaved for gradient-based inference.
    si_fraction = (1.0 - 1.0e-6) * jnp.tanh(si)
    return torus * (1.0 + si_fraction * si_profile)


def _feii_component(wave, template_flux_on_wave, norm, fwhm_kms, shift_frac):
    """Broaden, shift, and normalize the Fe II template contribution.

    Parameters
    ----------
    wave : jax.Array
        Rest-frame wavelengths in Angstrom, shape (n_wave,).
    template_flux_on_wave : jax.Array
        Fe II template interpolated onto ``wave``, shape (n_wave,).
    norm : float or jax.Array
        Fe II amplitude in W/Angstrom multiplying the template.
    fwhm_kms : float or jax.Array
        Fe II broadening FWHM in km/s.
    shift_frac : float or jax.Array
        Fractional velocity shift v/c.
    """
    sigma_kms = jnp.maximum(fwhm_kms / (2.0 * jnp.sqrt(2.0 * jnp.log(2.0))), 10.0)
    return norm * _shift_and_broaden_single_spectrum_lnlam(jnp.log(wave), jnp.maximum(template_flux_on_wave, 0.0), C_KMS * shift_frac, sigma_kms)


def _balmer_continuum_jax(wave, balmer_norm, balmer_te, balmer_tau, balmer_vel):
    """Evaluate the AGN Balmer continuum with the shared model (:func:`jaxsedfit.spectral.balmer.balmer_continuum`).

    Parameters
    ----------
    wave : jax.Array
        Rest-frame wavelengths in Angstrom, shape (n_wave,).
    balmer_norm : float or jax.Array
        L_lambda at the Balmer edge (before broadening) in W/Angstrom.
    balmer_te : float
        Electron temperature in K.
    balmer_tau : float or jax.Array
        Optical depth at the Balmer edge.
    balmer_vel : float or jax.Array
        Velocity broadening of the edge in km/s. This is a Gaussian sigma, not
        a FWHM. A 3000 km/s FWHM corresponds to about 1274 km/s.
    """
    return balmer_continuum(wave, balmer_norm, balmer_tau, balmer_vel, te=balmer_te)


def _native_balmer_series(wave, line_wave, line_blagn, line_lumin, width_kms, balmer_norm, balmer_vel):
    """Render the Balmer series above the native table's last broad Balmer line.

    The native (GRAHSP) line table ends with H-gamma, so the series starts at
    H-delta and no transition is counted twice. The table stays identical to
    upstream GRAHSP. The series has the width of the native broad lines and
    continues the Balmer decrement of the table: the lines use the case-B
    ratios to the table's broad H-gamma, so the scale factor on case B
    (relative to H-beta) is the table's H-gamma/H-beta divided by the case-B
    0.468. The default table has H-gamma/H-beta = 0.25, which gives 0.53.
    Photometry alone cannot constrain a free factor. A custom table without
    broad H-beta ties the series to the Balmer continuum at the edge
    (:func:`jaxsedfit.spectral.balmer.continuum_tied_series_anchor`) with factor 1.

    Parameters
    ----------
    wave : jax.Array
        Rest-frame wavelengths in Angstrom.
    line_wave, line_blagn : numpy.ndarray
        Static rest-frame wavelengths (Angstrom) and broad weights of the native table.
    line_lumin : jax.Array
        Native broad-line amplitudes (GRAHSP convention, see :func:`_line_gaussians`).
    width_kms : float or jax.Array
        Broad-line FWHM in km/s.
    balmer_norm, balmer_vel : jax.Array
        Balmer continuum L_lambda at the edge (W/Angstrom) and velocity sigma (km/s).
    """
    line_wave_np = np.asarray(line_wave, dtype=float)
    broad = np.asarray(line_blagn, dtype=float) > 0
    plan = balmer_series_plan(line_wave_np, broad, line_wave_np, broad)
    if plan["hbeta"] is None:
        amp, dmu, sig = continuum_tied_series_anchor(balmer_norm, balmer_vel)
        return render_balmer_series(wave, amp, dmu, sig, 1.0, flux_density="flambda", n_min=plan["n_min"])
    hbeta = int(plan["hbeta"][0])
    hgamma = [i for i, w in enumerate(line_wave_np) if broad[i] and balmer_level(w) == 5]
    scale = (
        line_lumin[hgamma[0]] / jnp.maximum(line_lumin[hbeta], 1.0e-300) / CASE_B_HGAMMA_TO_HBETA
        if hgamma
        else NATIVE_BALMER_SERIES_SCALE
    )
    sigma_ln = jnp.maximum(jnp.asarray(width_kms, dtype=jnp.float64), 1.0) * _FWHM_TO_SIGMA / C_KMS
    # Peak L_lambda of the H-beta Gaussian in the _line_gaussians convention.
    anchor_amp = line_lumin[hbeta] * 5100.0 / (jnp.sqrt(jnp.pi) * line_wave_np[hbeta] * sigma_ln)
    return render_balmer_series(
        wave,
        anchor_amp,
        jnp.zeros(1, dtype=jnp.float64),
        sigma_ln,
        scale,
        flux_density="flambda",
        n_min=plan["n_min"],
    )


def _estimate_log_agn_amp_prior_loc(context: ModelContext, redshift: float) -> jnp.ndarray:
    """Estimate a rough log(lambda L_lambda, 5100 A) prior center from the photometry.

    Parameters
    ----------
    context : ModelContext
        Preloaded model context (data, templates, caches, and fit config).
    redshift : float
        Source redshift used to pick the band nearest rest 5100 Angstrom.
    """
    # Written in jnp (no Python branching on data) so it also traces when the
    # per-object context arrays are batched with jax.vmap.
    if len(context.filters) == 0:  # spectrum-only fit: no photometry to seed from
        return jnp.log(1.0e36)
    obs_fluxes_mjy = _np_to_jnp(context.fluxes)
    mask = _bool_to_jnp(context.positive_detected_mask) & jnp.isfinite(obs_fluxes_mjy) & (obs_fluxes_mjy > 0.0)
    filter_wavelength = jnp.asarray([f.effective_wavelength for f in context.filters], dtype=jnp.float64)
    target_obs_wave = 5100.0 * (1.0 + jnp.maximum(jnp.asarray(redshift, dtype=jnp.float64), 0.0))
    best_index = jnp.argmin(jnp.where(mask, jnp.abs(filter_wavelength - target_obs_wave), jnp.inf))
    flux_w_m2_hz = jnp.where(mask, obs_fluxes_mjy, 0.0)[best_index] * 1.0e-29
    nu_obs_hz = C_MS / jnp.maximum(filter_wavelength[best_index] * 1.0e-10, 1.0e-30)
    agn_amp_w = 4.0 * jnp.pi * jnp.asarray(context.luminosity_distance_m, dtype=jnp.float64) ** 2 * nu_obs_hz * flux_w_m2_hz
    return jnp.where(jnp.any(mask), jnp.log(jnp.clip(agn_amp_w, 1.0e30, 1.0e50)), jnp.log(1.0e36))


def _default_log_agn_amp_prior(context: ModelContext, redshift: float):
    """Return the default AGN luminosity prior.

    The photometry-seeded luminosity is an upper-envelope estimate because the
    filter flux includes host light. Center the default below that value so
    fit_agn=True allows weak/no AGN solutions instead of expecting the AGN to
    explain the full optical continuum.
    """
    photometry_seeded_loc = _estimate_log_agn_amp_prior_loc(context, redshift)
    return dist.Normal(photometry_seeded_loc - 4.0, 3.0)
