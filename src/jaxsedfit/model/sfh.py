"""Star-formation histories: CIGALE-like delayed and burst SFHs, Diffstar age weights and sSFR priors."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from diffmah.diffmah_kernels import DEFAULT_MAH_PARAMS
from diffstar import calc_sfh_singlegal
from diffstar.defaults import FB as DIFFSTAR_FB
from diffstar.defaults import LGT0 as DIFFSTAR_LGT0

from .constants import _SSP_BIN_QUAD_NODES, _SSP_BIN_QUAD_WEIGHTS, BURST_RISE_GYR
from .metallicity import _lgmet_weights
from .priors import _prior_distribution


def _cigale_delayed_sfh_shape(elapsed_gyr, tau_gyr, age_gyr):
    """Return the no-burst CIGALE v2025.1 delayed-tau SFH shape.

    This is the continuous-grid equivalent of ``sfhdelayed.py`` in CIGALE
    v2025.1, where ``SFR(t) = t exp(-t / tau) / tau**2``. CIGALE evaluates
    the expression on a 1 Myr grid; jaxsedfit evaluates the same expression on
    its JAX SFH grid and normalizes it to the requested formed stellar mass.

    Upstream source:
    https://gitlab.lam.fr/cigale/cigale/-/blob/v2025.1/pcigale/sed_modules/sfhdelayed.py

    Parameters
    ----------
    elapsed_gyr : float or jax.Array
        Time since the onset of star formation in Gyr.
    tau_gyr : float or jax.Array
        Delayed-SFH e-folding time in Gyr.
    age_gyr : float or jax.Array
        Maximum elapsed time supported by the model in Gyr.
    """
    elapsed_gyr = jnp.asarray(elapsed_gyr, dtype=jnp.float64)
    tau_gyr = jnp.maximum(jnp.asarray(tau_gyr, dtype=jnp.float64), 1.0e-12)
    age_gyr = jnp.asarray(age_gyr, dtype=jnp.float64)
    shape = elapsed_gyr * jnp.exp(-elapsed_gyr / tau_gyr) / (tau_gyr * tau_gyr)
    return jnp.where((elapsed_gyr > 0.0) & (elapsed_gyr <= age_gyr), shape, 0.0)


def _ssp_log_age_bin_edges(ssp_lg_age_gyr):
    """Return logarithmic bin edges centered on the tabulated SSP ages."""
    lg_age = jnp.asarray(ssp_lg_age_gyr, dtype=jnp.float64)
    interior = 0.5 * (lg_age[:-1] + lg_age[1:])
    first = lg_age[0] - 0.5 * (lg_age[1] - lg_age[0])
    last = lg_age[-1] + 0.5 * (lg_age[-1] - lg_age[-2])
    return jnp.concatenate((first[None], interior, last[None]))


def _delayed_sfh_cumulative_mass(elapsed_gyr, tau_gyr):
    """Integral from zero to ``elapsed_gyr`` of the delayed-tau SFH shape."""
    elapsed_gyr = jnp.maximum(jnp.asarray(elapsed_gyr, dtype=jnp.float64), 0.0)
    tau_gyr = jnp.maximum(jnp.asarray(tau_gyr, dtype=jnp.float64), 1.0e-12)
    x = elapsed_gyr / tau_gyr
    return -jnp.expm1(-x) - x * jnp.exp(-x)


def _analytic_delayed_ssp_weights(
    age_gyr,
    tau_gyr,
    gal_lgmet,
    gal_lgmet_scatter,
    ssp_lgmet,
    ssp_lg_age_gyr,
):
    """Exact delayed-SFH mass weights in the native SSP stellar-age bins.

    The delayed SFH has an analytic antiderivative, so its mass contribution
    to each SSP age bin does not require an auxiliary cosmic-time grid.
    """
    age_weights = _analytic_delayed_age_weights(age_gyr, tau_gyr, ssp_lg_age_gyr)
    lgmet_weights = _lgmet_weights(
        gal_lgmet, gal_lgmet_scatter, ssp_lgmet
    )
    weights = lgmet_weights[:, None] * age_weights[None, :]
    weights = weights / jnp.maximum(jnp.sum(weights), 1.0e-30)
    return weights, lgmet_weights, age_weights


def _analytic_delayed_age_weights(age_gyr, tau_gyr, ssp_lg_age_gyr):
    """Exact normalized delayed-SFH mass weights in SSP stellar-age bins."""
    age_gyr = jnp.maximum(jnp.asarray(age_gyr, dtype=jnp.float64), 0.0)
    age_edges_gyr = 10.0 ** _ssp_log_age_bin_edges(ssp_lg_age_gyr)
    # Stellar age increases in the opposite direction to formation time.
    elapsed_lo = jnp.clip(age_gyr - age_edges_gyr[1:], 0.0, age_gyr)
    elapsed_hi = jnp.clip(age_gyr - age_edges_gyr[:-1], 0.0, age_gyr)
    bin_mass = _delayed_sfh_cumulative_mass(elapsed_hi, tau_gyr) - _delayed_sfh_cumulative_mass(
        elapsed_lo, tau_gyr
    )
    return bin_mass / jnp.maximum(jnp.sum(bin_mass), 1.0e-30)


def _analytic_delayed_burst_age_weights(
    age_gyr,
    tau_gyr,
    burst_fraction,
    burst_age_gyr,
    burst_tau_gyr,
    ssp_lg_age_gyr,
):
    """Smooth SSP age weights for a delayed SFH plus exponential burst.

    The recent burst has a short logistic rise rather than a discontinuous
    Heaviside onset. Its analytic smooth cumulative mass keeps derivatives
    continuous as the burst onset moves across SSP bin edges.
    """
    age_gyr = jnp.maximum(jnp.asarray(age_gyr, dtype=jnp.float64), 0.0)
    burst_fraction = jnp.clip(
        jnp.asarray(burst_fraction, dtype=jnp.float64), 0.0, 1.0 - 1.0e-8
    )
    burst_age_gyr = jnp.clip(
        jnp.asarray(burst_age_gyr, dtype=jnp.float64), 1.0e-12, age_gyr
    )
    burst_tau_gyr = jnp.maximum(
        jnp.asarray(burst_tau_gyr, dtype=jnp.float64), 1.0e-12
    )
    age_edges_gyr = 10.0 ** _ssp_log_age_bin_edges(ssp_lg_age_gyr)
    elapsed_lo = jnp.clip(age_gyr - age_edges_gyr[1:], 0.0, age_gyr)
    elapsed_hi = jnp.clip(age_gyr - age_edges_gyr[:-1], 0.0, age_gyr)

    main_bin_mass = _delayed_sfh_cumulative_mass(
        elapsed_hi, tau_gyr
    ) - _delayed_sfh_cumulative_mass(elapsed_lo, tau_gyr)
    burst_bin_mass = _exponential_burst_cumulative_mass(
        elapsed_hi, age_gyr, burst_age_gyr, burst_tau_gyr
    ) - _exponential_burst_cumulative_mass(
        elapsed_lo, age_gyr, burst_age_gyr, burst_tau_gyr
    )
    main_total = _delayed_sfh_cumulative_mass(age_gyr, tau_gyr)
    burst_total = jnp.sum(burst_bin_mass)
    burst_scale = (
        burst_fraction
        / jnp.maximum(1.0 - burst_fraction, 1.0e-8)
        * main_total
        / jnp.maximum(burst_total, 1.0e-30)
    )
    age_weights = main_bin_mass + burst_scale * burst_bin_mass
    return age_weights / jnp.maximum(jnp.sum(age_weights), 1.0e-30)


def _exponential_burst_cumulative_mass(elapsed_gyr, age_gyr, burst_age_gyr, burst_tau_gyr):
    """Smooth cumulative mass of the unit-amplitude exponential burst."""
    burst_start = age_gyr - burst_age_gyr
    rise_gyr = jnp.asarray(BURST_RISE_GYR, dtype=jnp.float64)
    duration = rise_gyr * (
        jax.nn.softplus((elapsed_gyr - burst_start) / rise_gyr)
        - jax.nn.softplus(-burst_start / rise_gyr)
    )
    return burst_tau_gyr * (-jnp.expm1(-duration / burst_tau_gyr))


def _smooth_exponential_burst_shape(
    elapsed_gyr,
    age_gyr,
    burst_age_gyr,
    burst_tau_gyr,
    rise_gyr=BURST_RISE_GYR,
):
    """Return an exponential burst with a smooth, positive logistic onset."""
    elapsed_gyr = jnp.asarray(elapsed_gyr, dtype=jnp.float64)
    burst_start = jnp.asarray(age_gyr, dtype=jnp.float64) - jnp.asarray(
        burst_age_gyr, dtype=jnp.float64
    )
    burst_tau_gyr = jnp.maximum(jnp.asarray(burst_tau_gyr, dtype=jnp.float64), 1.0e-12)
    rise_gyr = jnp.asarray(rise_gyr, dtype=jnp.float64)
    since_start = elapsed_gyr - burst_start
    smooth_duration = rise_gyr * (
        jax.nn.softplus(since_start / rise_gyr)
        - jax.nn.softplus(-burst_start / rise_gyr)
    )
    log_shape = jax.nn.log_sigmoid(since_start / rise_gyr) - smooth_duration / burst_tau_gyr
    return jnp.exp(log_shape)


def _diffstar_ssp_age_weights(
    bounded_diffstar_params,
    ssp_lg_age_gyr,
    t_obs_gyr,
    t_birth_min_gyr=0.01,
    quad_nodes=_SSP_BIN_QUAD_NODES,
    quad_weights=_SSP_BIN_QUAD_WEIGHTS,
):
    """Integrate a Diffstar SFH directly inside every native SSP age bin."""
    t_obs_gyr = jnp.asarray(t_obs_gyr, dtype=jnp.float64)
    t_birth_min_gyr = jnp.asarray(t_birth_min_gyr, dtype=jnp.float64)
    stellar_age_edges = 10.0 ** _ssp_log_age_bin_edges(ssp_lg_age_gyr)
    birth_lo = jnp.clip(t_obs_gyr - stellar_age_edges[1:], t_birth_min_gyr, t_obs_gyr)
    birth_hi = jnp.clip(t_obs_gyr - stellar_age_edges[:-1], t_birth_min_gyr, t_obs_gyr)
    half_width = 0.5 * jnp.maximum(birth_hi - birth_lo, 0.0)
    midpoint = 0.5 * (birth_hi + birth_lo)
    nodes = midpoint[:, None] + half_width[:, None] * jnp.asarray(
        quad_nodes, dtype=jnp.float64
    )[None, :]
    sfr = calc_sfh_singlegal(
        bounded_diffstar_params,
        DEFAULT_MAH_PARAMS,
        nodes.reshape((-1,)),
        lgt0=DIFFSTAR_LGT0,
        fb=DIFFSTAR_FB,
        return_smh=False,
    ).reshape(nodes.shape)
    bin_mass = half_width * jnp.sum(
        sfr * jnp.asarray(quad_weights, dtype=jnp.float64)[None, :], axis=1
    )
    age_weights = bin_mass / jnp.maximum(jnp.sum(bin_mass), 1.0e-30)
    return age_weights, bin_mass


def _cigale_delayed_burst_sfh_shape(
    elapsed_gyr,
    tau_gyr,
    age_gyr,
    burst_fraction,
    burst_age_gyr,
    burst_tau_gyr,
):
    """Return CIGALE ``sfhdelayed`` with its optional exponential burst.

    ``burst_fraction`` is the fraction of total formed mass in the recent
    component.  CIGALE scales the exponential burst so that its time integral
    relative to the main delayed component is ``f_burst / (1 - f_burst)``.
    The normalization uses the analytic time integrals of both components (the
    same ones used for the formed mass), so it does not depend on how well the
    SFH grid resolves a short main e-folding time.
    """
    elapsed_gyr = jnp.asarray(elapsed_gyr, dtype=jnp.float64)
    age_gyr = jnp.asarray(age_gyr, dtype=jnp.float64)
    burst_fraction = jnp.clip(jnp.asarray(burst_fraction, dtype=jnp.float64), 0.0, 1.0 - 1.0e-8)
    burst_age_gyr = jnp.clip(jnp.asarray(burst_age_gyr, dtype=jnp.float64), 1.0e-6, age_gyr)
    burst_tau_gyr = jnp.maximum(jnp.asarray(burst_tau_gyr, dtype=jnp.float64), 1.0e-12)

    main = _cigale_delayed_sfh_shape(elapsed_gyr, tau_gyr, age_gyr)
    burst = _smooth_exponential_burst_shape(
        elapsed_gyr,
        age_gyr,
        burst_age_gyr,
        burst_tau_gyr,
    )
    main_integral = _delayed_sfh_cumulative_mass(age_gyr, tau_gyr)
    burst_integral = _exponential_burst_cumulative_mass(age_gyr, age_gyr, burst_age_gyr, burst_tau_gyr)
    burst_scale = (
        burst_fraction
        / jnp.maximum(1.0 - burst_fraction, 1.0e-8)
        * main_integral
        / jnp.maximum(burst_integral, 1.0e-30)
    )
    return main + burst_scale * burst


def _delayed_ssfr_age_product(x):
    """sSFR x age for a delayed-tau SFH at ``x = age / tau`` (sSFR per formed mass).

    Equals ``x**2 exp(-x) / (1 - exp(-x) (1 + x))``; it decreases monotonically from 2
    (``x -> 0``, constant SFR) to 0 (``x -> infinity``, quenched).
    """
    x = jnp.maximum(jnp.asarray(x, dtype=jnp.float64), 1.0e-12)
    small = x < 1.0e-3
    xs = jnp.where(small, 1.0, x)
    formed = -jnp.expm1(-xs) - xs * jnp.exp(-xs)
    return jnp.where(small, 2.0 - 2.0 * x / 3.0, xs * xs * jnp.exp(-xs) / jnp.maximum(formed, 1.0e-300))


def _solve_delayed_x(target_product, n_bisect=60):
    """``x = age / tau`` with ``_delayed_ssfr_age_product(x) = target_product`` (0 < target < 2).

    Bisection in log x (without gradients) followed by one Newton step, so the result carries
    the exact implicit derivative with respect to ``target_product`` for gradient-based samplers.
    """
    target = jnp.clip(jnp.asarray(target_product, dtype=jnp.float64), 1.0e-300, 2.0 - 1.0e-9)
    t0 = jax.lax.stop_gradient(target)

    def body(_, bounds):
        lo, hi = bounds
        mid = 0.5 * (lo + hi)
        above = _delayed_ssfr_age_product(jnp.exp(mid)) > t0
        return jnp.where(above, mid, lo), jnp.where(above, hi, mid)

    lo, hi = jax.lax.fori_loop(0, n_bisect, body, (jnp.log(1.0e-6), jnp.log(700.0)))
    x0 = jax.lax.stop_gradient(jnp.exp(0.5 * (lo + hi)))
    h0, dh = jax.jvp(_delayed_ssfr_age_product, (x0,), (jnp.ones_like(x0),))
    dh = jnp.where(jnp.abs(dh) > 1.0e-300, dh, -1.0e-300)
    return jnp.maximum(x0 - (h0 - target) / dh, 1.0e-6)


def _burst_ssfr_per_yr(age_gyr, burst_age_gyr, burst_tau_gyr):
    """Current SFR of the smooth exponential burst divided by the mass it formed (yr^-1)."""
    current = _smooth_exponential_burst_shape(age_gyr, age_gyr, burst_age_gyr, burst_tau_gyr)
    formed = _exponential_burst_cumulative_mass(age_gyr, age_gyr, burst_age_gyr, burst_tau_gyr)
    return current / jnp.maximum(formed * 1.0e9, 1.0e-300)


def _sample_delayed_burst_parameters(prior_config, age_gyr):
    """Sample the burst fraction, age and e-folding time of the delayed + burst SFH."""
    log_burst_fraction = numpyro.sample(
        "log_sfh_burst_fraction",
        _prior_distribution(
            prior_config,
            "log_sfh_burst_fraction",
            dist.Uniform(np.log(1.0e-4), np.log(0.2)),
        ),
    )
    burst_age_upper = jnp.minimum(age_gyr, 0.5)
    log_burst_age_gyr = numpyro.sample(
        "log_sfh_burst_age_gyr",
        _prior_distribution(
            prior_config,
            "log_sfh_burst_age_gyr",
            dist.Uniform(np.log(0.01), jnp.log(burst_age_upper)),
        ),
    )
    log_burst_tau_gyr = numpyro.sample(
        "log_sfh_burst_tau_gyr",
        _prior_distribution(
            prior_config,
            "log_sfh_burst_tau_gyr",
            dist.Uniform(np.log(0.01), np.log(0.2)),
        ),
    )
    return jnp.exp(log_burst_fraction), jnp.exp(log_burst_age_gyr), jnp.exp(log_burst_tau_gyr)


def _sample_ssfr_uniform_sfh(prior_config, cfg, physical_min_age, physical_max_age, use_burst):
    """Optional SFH prior uniform in log10 sSFR (``GalaxyConfig.sfh_prior = "ssfr_uniform"``).

    Samples ``log_sfh_ssfr`` (log10 of the current SFR per formed stellar mass, yr^-1) uniformly
    in ``GalaxyConfig.ssfr_prior_range`` (or a user prior under that name), then the SFH age
    log-uniformly between the default minimum age and the largest age that can still reach that
    sSFR (a delayed-tau SFH has sSFR x age < 2), then solves for tau. With the delayed + burst
    SFH the burst parameters are sampled as usual and tau is chosen so that the total sSFR,
    ``(1 - f_burst) sSFR_main + f_burst sSFR_burst``, equals the sampled value; when the burst
    alone already exceeds it (or the main component cannot reach it) the main sSFR is clipped
    to the feasible range, so the burst-mode prior is uniform only approximately there.
    Returns ``(log_age_gyr, log_tau_gyr, burst_params)``.
    """
    for key in ("log_sfh_age_gyr", "log_sfh_tau_gyr", "log_sfh_tau_over_age"):
        if key in prior_config:
            raise ValueError(
                f"galaxy.sfh_prior='ssfr_uniform' sets the {key} prior itself; "
                "set a prior on log_sfh_ssfr instead, or use sfh_prior='age_tau'."
            )
    default_max_age = jnp.minimum(10.0, physical_max_age)
    default_min_age = jnp.minimum(max(10.0**-0.8, physical_min_age), default_max_age / 1.01)
    lo, hi = (float(v) for v in cfg.ssfr_prior_range)
    # a delayed-tau SFH reaches at most sSFR = 2 / age; leave 5% margin at the minimum age
    hi_eff = jnp.minimum(hi, jnp.log10(1.9 / (default_min_age * 1.0e9)))
    lo_eff = jnp.minimum(lo, hi_eff - 1.0e-3)
    log_ssfr = numpyro.sample(
        "log_sfh_ssfr",
        _prior_distribution(prior_config, "log_sfh_ssfr", dist.Uniform(lo_eff, hi_eff)),
    )
    ssfr = 10.0**log_ssfr
    age_cap = jnp.clip(1.9 / (ssfr * 1.0e9), default_min_age * 1.0001, default_max_age)
    log_age_gyr = numpyro.sample(
        "log_sfh_age_gyr",
        dist.Uniform(jnp.log(default_min_age), jnp.log(age_cap)),
    )
    age_gyr = jnp.exp(log_age_gyr)
    burst = (None, None, None)
    ssfr_main = ssfr
    if use_burst:
        burst = _sample_delayed_burst_parameters(prior_config, age_gyr)
        burst_fraction, burst_age_gyr, burst_tau_gyr = burst
        ssfr_burst = _burst_ssfr_per_yr(age_gyr, burst_age_gyr, burst_tau_gyr)
        ssfr_main = (ssfr - burst_fraction * ssfr_burst) / jnp.maximum(1.0 - burst_fraction, 1.0e-8)
    product = jnp.clip(ssfr_main * age_gyr * 1.0e9, 1.0e-300, 1.999)
    x = _solve_delayed_x(product)
    log_tau_gyr = numpyro.deterministic("log_sfh_tau_gyr", log_age_gyr - jnp.log(x))
    return log_age_gyr, log_tau_gyr, burst
