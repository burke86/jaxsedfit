"""AGN variability between epochs of photometry and spectra."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist

from .constants import ERG_PER_WATT
from .priors import _prior_distribution


def _agn_variability_nev(agn_bol_lum_w, max_nev):
    """Return the Simm+2016-inspired fractional variability variance cap.

    Parameters
    ----------
    agn_bol_lum_w : float or jax.Array
        AGN bolometric luminosity in W.
    max_nev : float or jax.Array
        Upper cap on the normalized excess variance.
    """
    agn_bol_lum_w = jnp.maximum(jnp.asarray(agn_bol_lum_w, dtype=jnp.float64), 1.0e-30)
    max_nev = jnp.maximum(jnp.asarray(max_nev, dtype=jnp.float64), 1.0e-6)
    log_lbol_erg_s = jnp.log10(agn_bol_lum_w * ERG_PER_WATT)
    l45 = log_lbol_erg_s - 45.0
    simm_nev = 10.0 ** (-1.43 - 0.74 * l45)
    # Smooth generalized minimum: close to the smaller input without the kink
    # in the likelihood geometry at simm_nev == max_nev.
    smoothness = jnp.asarray(8.0, dtype=jnp.float64)
    return jnp.exp(
        -jnp.logaddexp(
            -smoothness * jnp.log(max_nev),
            -smoothness * jnp.log(simm_nev),
        )
        / smoothness
    )


def _spectrum_agn_variability_factor(log_amplitude, variability_index, rest_wave, pivot_rest_a):
    """Return the multiplicative factor on the AGN disk flux of a variable epoch.

    The log flux ratio to the reference (photometric) state is
    ``log_amplitude * (rest_wave / pivot_rest_a) ** (-variability_index)``.
    For ``variability_index > 0`` the fractional change grows toward the blue,
    so a brighter epoch is also a bluer epoch, and the factor stays positive
    at every wavelength.

    Parameters
    ----------
    log_amplitude : float or jax.Array
        Natural-log flux ratio at ``pivot_rest_a``, per pixel or scalar.
    variability_index : float or jax.Array
        Power-law index of the fractional variability amplitude with wavelength.
    rest_wave : jax.Array
        Rest-frame wavelength in Angstrom.
    pivot_rest_a : float
        Rest-frame pivot wavelength in Angstrom.
    """
    rest_wave = jnp.maximum(jnp.asarray(rest_wave, dtype=jnp.float64), 1.0)
    shape = (rest_wave / pivot_rest_a) ** (-jnp.asarray(variability_index, dtype=jnp.float64))
    return jnp.exp(jnp.asarray(log_amplitude, dtype=jnp.float64) * shape)


def _sample_agn_variability_index(cfg, prior_config):
    """Sample (or fix) the wavelength index of the AGN fractional variability.

    The index is shared by the spectral variability term and the
    photometric variance term.
    """
    lcfg = cfg.likelihood
    if bool(lcfg.fit_agn_variability_index):
        return numpyro.sample(
            "agn_variability_index",
            _prior_distribution(
                prior_config,
                "agn_variability_index",
                dist.TruncatedNormal(
                    float(lcfg.agn_variability_index),
                    float(lcfg.agn_variability_index_prior_sigma),
                    low=0.0,
                ),
            ),
        )
    return jnp.asarray(float(lcfg.agn_variability_index), dtype=jnp.float64)


AGN_VARIABILITY_RESPONSIVITY_PARTS = (
    "broad_uv",
    "broad_mgii",
    "broad_balmer",
    "feii",
    "balmer_continuum",
    "torus",
)
# Rest-frame edges (Angstrom) between the broad-line responsivity families:
# UV (C IV, C III], Ly alpha) | Mg II | Balmer.
AGN_BROAD_LINE_FAMILY_EDGES_A = (2000.0, 3500.0)


def _agn_variability_responsivities(cfg, prior_config, sample_parts=()):
    """Return the AGN variability responsivity of each part.

    Parts in ``sample_parts`` are sampled as ``agn_responsivity_<part>`` from a
    Normal prior truncated to [0, 1.5] (overridable through ``prior_config``)
    when ``fit_agn_variability_responsivity`` is set. Every other part is fixed
    at its prior mean.
    """
    lcfg = cfg.likelihood
    table = dict(lcfg.agn_variability_responsivity)
    unknown = set(table) - set(AGN_VARIABILITY_RESPONSIVITY_PARTS)
    if unknown:
        raise ValueError(f"Unknown agn_variability_responsivity parts: {sorted(unknown)}")
    out = {}
    for part in AGN_VARIABILITY_RESPONSIVITY_PARTS:
        mean, sigma = table.get(part, (0.0, 0.0))
        if bool(lcfg.fit_agn_variability_responsivity) and part in sample_parts and float(sigma) > 0.0:
            site = f"agn_responsivity_{part}"
            out[part] = numpyro.sample(
                site,
                _prior_distribution(
                    prior_config,
                    site,
                    dist.TruncatedNormal(float(mean), float(sigma), low=0.0, high=1.5),
                ),
            )
        else:
            out[part] = jnp.asarray(float(mean), dtype=jnp.float64)
    return out


def _broad_line_responsivity(responsivity, rest_wave):
    """Return the broad-line responsivity at each rest wavelength (Angstrom)."""
    rest_wave = jnp.asarray(rest_wave, dtype=jnp.float64)
    uv_edge, mgii_edge = AGN_BROAD_LINE_FAMILY_EDGES_A
    return jnp.where(
        rest_wave < uv_edge,
        responsivity["broad_uv"],
        jnp.where(rest_wave < mgii_edge, responsivity["broad_mgii"], responsivity["broad_balmer"]),
    )


def _sample_spectrum_agn_variability(
    cfg,
    prior_config,
    agn_bol_luminosity,
    spec_wave_obs,
    redshift,
    spec_spectrum_index,
    n_spectra,
    responsivity_parts=(),
):
    """Sample the per-spectrum AGN variability state.

    The per-spectrum log amplitude is non-centered. A standard-Normal
    ``spectrum_agn_variability_z`` is multiplied by the prior width, which by
    default follows the Simm+2016 normalized excess variance at the current
    AGN luminosity. The wavelength index and the responsivities are shared by
    all spectra.

    Parameters
    ----------
    responsivity_parts : sequence of str
        Responsivity parts active in the spectral model; these are sampled.

    Returns
    -------
    dict
        ``disk`` (multiplicative factor on the disk flux at each pixel),
        ``pixel_log_amplitude`` (ln A of the spectrum of each pixel),
        ``log_amplitude`` (one value per spectrum, scalar for one spectrum),
        ``index`` (shared wavelength index) and ``responsivity`` (by part).
    """
    lcfg = cfg.likelihood
    if lcfg.spectrum_agn_variability_prior_sigma_dex is None:
        nev = _agn_variability_nev(agn_bol_luminosity, lcfg.agn_nev)
        sigma_ln = jnp.sqrt(jnp.log1p(nev))
    else:
        sigma_ln = jnp.asarray(
            np.log(10.0) * float(lcfg.spectrum_agn_variability_prior_sigma_dex),
            dtype=jnp.float64,
        )
    z_prior = dist.Normal(0.0, 1.0)
    z = numpyro.sample(
        "spectrum_agn_variability_z",
        z_prior.expand([n_spectra]).to_event(1) if n_spectra > 1 else z_prior,
    )
    log_amplitude = sigma_ln * z
    variability_index = _sample_agn_variability_index(cfg, prior_config)
    responsivity = _agn_variability_responsivities(cfg, prior_config, responsivity_parts)
    pixel_log_amplitude = log_amplitude[spec_spectrum_index] if n_spectra > 1 else log_amplitude
    rest_wave = spec_wave_obs / jnp.maximum(1.0 + redshift, 1.0e-8)
    disk_factor = _spectrum_agn_variability_factor(
        pixel_log_amplitude,
        variability_index,
        rest_wave,
        float(lcfg.agn_variability_pivot_rest_a),
    )
    numpyro.deterministic("spectrum_agn_log_amplitude", log_amplitude)
    numpyro.deterministic("spectrum_agn_variability_sigma_ln", sigma_ln)
    return {
        "disk": disk_factor,
        "pixel_log_amplitude": pixel_log_amplitude * jnp.ones_like(rest_wave),
        "log_amplitude": log_amplitude,
        "index": variability_index,
        "responsivity": responsivity,
        "rest_wave": rest_wave,
    }
