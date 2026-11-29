"""Host-galaxy stellar population: SSP basis contraction, surviving mass and host builders."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from diffmah.diffmah_kernels import DEFAULT_MAH_PARAMS
from diffstar import (
    DEFAULT_DIFFSTAR_U_PARAMS,
    DiffstarUParams,
    calc_sfh_singlegal,
    get_bounded_diffstar_params,
)
from diffstar.defaults import FB as DIFFSTAR_FB
from diffstar.defaults import LGT0 as DIFFSTAR_LGT0

from ..context.build import ModelContext
from .cosmology import _flat_lcdm_age_gyr_jax
from .metallicity import (
    _fixed_metallicity_host_basis,
    _host_metallicity_parameters,
    _lgmet_weights,
)
from .priors import _sample_bounded_normal, _sample_log_stellar_mass, _sample_prior
from .sfh import (
    _analytic_delayed_age_weights,
    _analytic_delayed_burst_age_weights,
    _cigale_delayed_burst_sfh_shape,
    _cigale_delayed_sfh_shape,
    _delayed_sfh_cumulative_mass,
    _diffstar_ssp_age_weights,
    _exponential_burst_cumulative_mass,
    _sample_delayed_burst_parameters,
    _sample_ssfr_uniform_sfh,
)
from .utils import _np_to_jnp


def _surviving_mass_fraction(surviving_frac_by_age, age_weights, host_weights):
    """Surviving stellar mass per formed mass of the weighted SSP mixture.

    Parameters
    ----------
    surviving_frac_by_age : jax.Array
        Surviving fraction of each SSP, shape (n_age,) for the IMF-based DSPS
        calibration or (n_met, n_age) for a table supplied by the SSP library.
    age_weights : jax.Array
        Normalized formed-mass weights of the SSP ages, shape (n_age,).
    host_weights : jax.Array
        Normalized formed-mass weights of the SSPs, shape (n_met, n_age).
    """
    surviving_frac_by_age = jnp.asarray(surviving_frac_by_age, dtype=jnp.float64)
    if surviving_frac_by_age.ndim == 2:
        fraction = jnp.sum(host_weights * surviving_frac_by_age)
    else:
        fraction = jnp.sum(age_weights * surviving_frac_by_age)
    return jnp.clip(fraction, 1e-12, 1.0)


def _contract_ssp_basis(weights, basis, axes, scale=1.0):
    """Return scale * sum(weights * basis) over ``axes`` in float64.

    jaxsedfit stores the SSP bases in float32, divided by their maximum, with a
    float64 scale (see ``context.HostBasisJax``). Contracting in the basis dtype
    halves the memory traffic of these contractions, the largest arrays read in
    each model evaluation. A float64 basis is contracted in float64.

    Parameters
    ----------
    weights : jax.Array
        SSP weights.
    basis : jax.Array
        SSP basis (``HostBasisJax.rest_llambda``).
    axes : int or tuple
        ``jnp.tensordot`` axes.
    scale : float or jax.Array
        ``HostBasisJax.rest_llambda_scale``.
    """
    basis = jnp.asarray(basis)
    contracted = jnp.tensordot(jnp.asarray(weights).astype(basis.dtype), basis, axes=axes)
    return contracted.astype(jnp.float64) * jnp.asarray(scale, dtype=jnp.float64)


def _young_age_indices(host_basis_jax, young_age_cut_myr):
    """Static indices of the SSP ages at or below ``young_age_cut_myr``, or None.

    None when the ages are traced (not known at trace time).
    """
    if isinstance(host_basis_jax.ssp_lg_age_gyr, jax.core.Tracer):
        return None
    age_myr = np.power(10.0, np.asarray(host_basis_jax.ssp_lg_age_gyr, dtype=float)) * 1.0e3
    return np.flatnonzero(age_myr <= float(young_age_cut_myr))


def _contract_host_basis(host_weights, age_weights, host_basis_rest, fixed_basis, scale=1.0):
    """Return sum_{met, age} w * basis, using the metallicity-collapsed basis when available.

    ``host_weights`` is the normalized outer product of the metallicity and age weights, so
    with constant metallicity weights it equals the normalized age weights against the
    pre-summed basis.
    """
    if fixed_basis is None:
        return _contract_ssp_basis(host_weights, host_basis_rest, ((0, 1), (0, 1)), scale)
    age_norm = age_weights / jnp.maximum(jnp.sum(age_weights), 1.0e-30)
    return _contract_ssp_basis(age_norm, fixed_basis, (0, 0), scale)


def _build_diffstar_host(
    context: ModelContext,
    prior_config: dict[str, Any],
    *,
    full_output: bool = True,
    shared_gal_lgmet=None,
    redshift=None,
):
    """Build the host-galaxy SED from Diffstar SFH and a precomputed SSP basis.

    Parameters
    ----------
    context : ModelContext
        Preloaded model context (data, templates, caches, and fit config).
    prior_config : dict[str, Any]
        Flat prior mapping keyed by NumPyro site name.
    full_output : bool
        If True, also return SSP weights and the scaled SFR/stellar-mass history tables.
    shared_gal_lgmet : float or jax.Array, optional
        Host metallicity in the SSP-grid coordinate, tied to the nebular gas
        metallicity (see ``_resolve_tied_metallicity``); None samples or fixes it
        independently.
    redshift : float or jax.Array, optional
        Source redshift; None uses ``context.fit_config.observation.redshift``.
    """
    ssp_lgmet = context.host_basis_jax.ssp_lgmet
    ssp_lg_age_gyr = context.host_basis_jax.ssp_lg_age_gyr
    host_basis_rest = context.host_basis_jax.rest_llambda
    surviving_frac_by_age = context.host_basis_jax.surviving_frac_by_age
    galaxy_cfg = context.fit_config.galaxy
    if redshift is None:
        redshift = jnp.asarray(context.fit_config.observation.redshift, dtype=jnp.float64)
    if bool(getattr(context.fit_config.observation, "fits_redshift", False)):
        t_obs_gyr = _flat_lcdm_age_gyr_jax(
            redshift,
            galaxy_cfg.cosmology_h0,
            galaxy_cfg.cosmology_om0,
        )
        gal_t_table = jnp.geomspace(
            jnp.asarray(galaxy_cfg.sfh_t_min_gyr, dtype=jnp.float64),
            jnp.maximum(t_obs_gyr, galaxy_cfg.sfh_t_min_gyr * 1.01),
            context.host_basis_jax.gal_t_table.size,
        )
    else:
        gal_t_table = context.host_basis_jax.gal_t_table
        t_obs_gyr = jnp.asarray(context.t_obs_gyr, dtype=jnp.float64)

    log_stellar_mass = _sample_log_stellar_mass(prior_config)

    u_params = {}
    for key in DEFAULT_DIFFSTAR_U_PARAMS._fields:
        default_loc = float(np.asarray(getattr(DEFAULT_DIFFSTAR_U_PARAMS, key)))
        u_params[key] = _sample_prior(prior_config, key, dist.Normal(default_loc, 1.0))
    bounded = get_bounded_diffstar_params(DiffstarUParams(**u_params))
    base_history = calc_sfh_singlegal(
        bounded,
        DEFAULT_MAH_PARAMS,
        gal_t_table,
        lgt0=DIFFSTAR_LGT0,
        fb=DIFFSTAR_FB,
        return_smh=True,
    )

    gal_lgmet, gal_lgmet_scatter = _host_metallicity_parameters(
        context,
        prior_config,
        shared_gal_lgmet,
    )
    age_weights, _ = _diffstar_ssp_age_weights(
        bounded,
        ssp_lg_age_gyr,
        t_obs_gyr,
        t_birth_min_gyr=gal_t_table[0],
    )
    lgmet_weights = _lgmet_weights(
        gal_lgmet, gal_lgmet_scatter, ssp_lgmet
    )
    host_weights = lgmet_weights[:, None] * age_weights[None, :]
    host_weights = host_weights / jnp.maximum(jnp.sum(host_weights), 1.0e-30)
    surviving_mass_fraction = _surviving_mass_fraction(surviving_frac_by_age, age_weights, host_weights)
    target_surviving_mass = 10.0**log_stellar_mass
    target_formed_mass = target_surviving_mass / surviving_mass_fraction
    # The original history remains the reported/scaled SFH diagnostic; only
    # its projection into SSP age bins uses the higher-accuracy quadrature.
    base_formed_mass = jnp.clip(base_history.smh[-1], 1e-30, 1.0e40)
    sfh_scale = target_formed_mass / base_formed_mass
    host_rest = target_formed_mass * _contract_host_basis(
        host_weights, age_weights, host_basis_rest, _fixed_metallicity_host_basis(context, prior_config),
        getattr(context.host_basis_jax, "rest_llambda_scale", 1.0),
    )
    state = {
        "host_rest": host_rest,
        "log_stellar_mass": log_stellar_mass,
        "surviving_mass_fraction": surviving_mass_fraction,
        "formed_mass": target_formed_mass,
        "sfh_scale": sfh_scale,
        "gal_lgmet": gal_lgmet,
        "gal_lgmet_scatter": gal_lgmet_scatter,
        "host_age_weights": age_weights,
        "host_lgmet_weights": lgmet_weights,
        "host_ssp_weights": host_weights,
        "ssp_lg_age_gyr": ssp_lg_age_gyr,
        "ssp_lgmet": ssp_lgmet,
        "sfh_age_gyr": jnp.asarray(0.0, dtype=jnp.float64),
        "sfh_tau_gyr": jnp.asarray(0.0, dtype=jnp.float64),
        "current_sfr": base_history.sfh[-1] * sfh_scale,
    }
    if not full_output:
        return state
    scaled_sfh = base_history.sfh * sfh_scale
    scaled_smh = base_history.smh * sfh_scale
    state.update(
        {
            "host_age_weights": age_weights,
            "host_lgmet_weights": lgmet_weights,
            "host_ssp_weights": host_weights,
            "gal_sfr_table": scaled_sfh,
            "gal_smh_table": scaled_smh,
        }
    )
    return state


def _build_delayed_host(
    context: ModelContext,
    prior_config: dict[str, Any],
    *,
    full_output: bool = True,
    shared_gal_lgmet=None,
    redshift=None,
):
    """Build the host-galaxy SED from a CIGALE-like delayed-tau SFH.

    Parameters
    ----------
    context : ModelContext
        Preloaded model context (data, templates, caches, and fit config).
    prior_config : dict[str, Any]
        Flat prior mapping keyed by NumPyro site name.
    full_output : bool
        If True, also return SSP weights and the scaled SFR/stellar-mass history tables.
    shared_gal_lgmet : float or jax.Array, optional
        Host metallicity in the SSP-grid coordinate, tied to the nebular gas
        metallicity (see ``_resolve_tied_metallicity``); None samples or fixes it
        independently.
    redshift : float or jax.Array, optional
        Source redshift; None uses ``context.fit_config.observation.redshift``.
    """
    ssp_lgmet = context.host_basis_jax.ssp_lgmet
    ssp_lg_age_gyr = context.host_basis_jax.ssp_lg_age_gyr
    host_basis_rest = context.host_basis_jax.rest_llambda
    surviving_frac_by_age = context.host_basis_jax.surviving_frac_by_age
    cfg = context.fit_config.galaxy
    if redshift is None:
        redshift = jnp.asarray(context.fit_config.observation.redshift, dtype=jnp.float64)
    if bool(getattr(context.fit_config.observation, "fits_redshift", False)):
        t_obs_gyr = _flat_lcdm_age_gyr_jax(
            redshift,
            cfg.cosmology_h0,
            cfg.cosmology_om0,
        )
        gal_t_table = jnp.geomspace(
            jnp.asarray(cfg.sfh_t_min_gyr, dtype=jnp.float64),
            jnp.maximum(t_obs_gyr, cfg.sfh_t_min_gyr * 1.01),
            context.host_basis_jax.gal_t_table.size,
        )
    else:
        gal_t_table = context.host_basis_jax.gal_t_table
        t_obs_gyr = jnp.asarray(context.t_obs_gyr, dtype=jnp.float64)

    log_stellar_mass = _sample_log_stellar_mass(prior_config)
    physical_min_age = max(float(cfg.sfh_t_min_gyr), 1.0e-3)
    physical_max_age = jnp.maximum(t_obs_gyr, physical_min_age * 1.01)
    model_name = str(cfg.host_sfh_model).lower()
    use_burst = model_name in {"delayed_burst", "sfhdelayed_burst", "delayed-burst"}
    burst_params = None
    if str(getattr(cfg, "sfh_prior", "age_tau")).lower() == "ssfr_uniform":
        log_age_gyr, log_tau_gyr, burst_params = _sample_ssfr_uniform_sfh(
            prior_config, cfg, physical_min_age, physical_max_age, use_burst
        )
        log_tau_over_age = numpyro.deterministic("log_sfh_tau_over_age", log_tau_gyr - log_age_gyr)
    elif "log_sfh_age_gyr" in prior_config:
        log_age_gyr = _sample_bounded_normal(
            prior_config,
            "log_sfh_age_gyr",
            jnp.log(jnp.minimum(3.0, physical_max_age)),
            1.0,
            np.log(physical_min_age),
            jnp.log(physical_max_age),
        )
    else:
        # Continuous equivalent of the GRAHSP age_main grid: log-uniform
        # from 10^2.2 Myr to 10 Gyr, capped by the age of the Universe.
        default_max_age = jnp.minimum(10.0, physical_max_age)
        default_min_age = jnp.minimum(
            max(10.0**-0.8, physical_min_age),
            default_max_age / 1.01,
        )
        log_age_gyr = numpyro.sample(
            "log_sfh_age_gyr",
            dist.Uniform(jnp.log(default_min_age), jnp.log(default_max_age)),
        )
    age_gyr = jnp.exp(log_age_gyr)
    if burst_params is not None:
        pass  # sSFR-uniform prior: tau already solved from the sampled sSFR
    elif "log_sfh_tau_over_age" in prior_config:
        log_tau_over_age = _sample_bounded_normal(
            prior_config,
            "log_sfh_tau_over_age",
            0.0,
            float(cfg.tau_host_prior_scale),
            jnp.log(0.03 / age_gyr),
            jnp.log(30.0 / age_gyr),
        )
        log_tau_gyr = numpyro.deterministic("log_sfh_tau_gyr", log_age_gyr + log_tau_over_age)
    elif "log_sfh_tau_gyr" in prior_config:
        log_tau_gyr = _sample_bounded_normal(
            prior_config,
            "log_sfh_tau_gyr",
            np.log(1.0),
            float(cfg.tau_host_prior_scale),
            np.log(0.03),
            np.log(30.0),
        )
        log_tau_over_age = numpyro.deterministic("log_sfh_tau_over_age", log_tau_gyr - log_age_gyr)
    else:
        # Continuous equivalent of GRAHSP's independent tau_main grid.
        log_tau_gyr = numpyro.sample(
            "log_sfh_tau_gyr",
            dist.Uniform(np.log(0.1), np.log(10.0)),
        )
        log_tau_over_age = numpyro.deterministic("log_sfh_tau_over_age", log_tau_gyr - log_age_gyr)
    tau_gyr = jnp.exp(log_tau_gyr)
    stellar_age_gyr = jnp.maximum(t_obs_gyr - gal_t_table, 0.0)
    sfh_age_gyr = age_gyr - stellar_age_gyr
    if use_burst:
        if burst_params is not None and burst_params[0] is not None:
            burst_fraction, burst_age_gyr, burst_tau_gyr = burst_params
        else:
            burst_fraction, burst_age_gyr, burst_tau_gyr = _sample_delayed_burst_parameters(prior_config, age_gyr)
        base_sfh = _cigale_delayed_burst_sfh_shape(
            sfh_age_gyr,
            tau_gyr,
            age_gyr,
            burst_fraction,
            burst_age_gyr,
            burst_tau_gyr,
        )
    else:
        burst_fraction = jnp.asarray(0.0, dtype=jnp.float64)
        burst_age_gyr = jnp.asarray(0.0, dtype=jnp.float64)
        burst_tau_gyr = jnp.asarray(0.0, dtype=jnp.float64)
        base_sfh = _cigale_delayed_sfh_shape(sfh_age_gyr, tau_gyr, age_gyr)
    elapsed_history = jnp.clip(sfh_age_gyr, 0.0, age_gyr)
    main_cumulative = _delayed_sfh_cumulative_mass(elapsed_history, tau_gyr)
    main_total = _delayed_sfh_cumulative_mass(age_gyr, tau_gyr)
    if use_burst:
        burst_cumulative = _exponential_burst_cumulative_mass(
            elapsed_history, age_gyr, burst_age_gyr, burst_tau_gyr
        )
        burst_total = _exponential_burst_cumulative_mass(
            age_gyr, age_gyr, burst_age_gyr, burst_tau_gyr
        )
        burst_scale = (
            burst_fraction
            / jnp.maximum(1.0 - burst_fraction, 1.0e-8)
            * main_total
            / jnp.maximum(burst_total, 1.0e-30)
        )
        base_smh = (main_cumulative + burst_scale * burst_cumulative) * 1.0e9
        base_formed_mass = jnp.maximum(
            main_total / jnp.maximum(1.0 - burst_fraction, 1.0e-8) * 1.0e9,
            1.0e-30,
        )
    else:
        base_smh = main_cumulative * 1.0e9
        base_formed_mass = jnp.maximum(main_total * 1.0e9, 1.0e-30)

    gal_lgmet, gal_lgmet_scatter = _host_metallicity_parameters(
        context,
        prior_config,
        shared_gal_lgmet,
    )
    if use_burst:
        age_weights = _analytic_delayed_burst_age_weights(
            age_gyr,
            tau_gyr,
            burst_fraction,
            burst_age_gyr,
            burst_tau_gyr,
            ssp_lg_age_gyr,
        )
    else:
        age_weights = _analytic_delayed_age_weights(age_gyr, tau_gyr, ssp_lg_age_gyr)
    lgmet_weights = _lgmet_weights(
        gal_lgmet, gal_lgmet_scatter, ssp_lgmet
    )
    host_weights = lgmet_weights[:, None] * age_weights[None, :]
    host_weights = host_weights / jnp.maximum(jnp.sum(host_weights), 1.0e-30)
    surviving_mass_fraction = _surviving_mass_fraction(surviving_frac_by_age, age_weights, host_weights)
    target_surviving_mass = 10.0**log_stellar_mass
    target_formed_mass = target_surviving_mass / surviving_mass_fraction
    sfh_scale = target_formed_mass / base_formed_mass
    host_rest = target_formed_mass * _contract_host_basis(
        host_weights, age_weights, host_basis_rest, _fixed_metallicity_host_basis(context, prior_config),
        getattr(context.host_basis_jax, "rest_llambda_scale", 1.0),
    )
    state = {
        "host_rest": host_rest,
        "log_stellar_mass": log_stellar_mass,
        "surviving_mass_fraction": surviving_mass_fraction,
        "formed_mass": target_formed_mass,
        "sfh_scale": sfh_scale,
        "gal_lgmet": gal_lgmet,
        "gal_lgmet_scatter": gal_lgmet_scatter,
        "host_age_weights": age_weights,
        "host_lgmet_weights": lgmet_weights,
        "host_ssp_weights": host_weights,
        "ssp_lg_age_gyr": ssp_lg_age_gyr,
        "ssp_lgmet": ssp_lgmet,
        "sfh_age_gyr": age_gyr,
        "sfh_tau_gyr": tau_gyr,
        "sfh_burst_fraction": burst_fraction,
        "sfh_burst_age_gyr": burst_age_gyr,
        "sfh_burst_tau_gyr": burst_tau_gyr,
        "current_sfr": base_sfh[-1] * sfh_scale,
    }
    if not full_output:
        return state
    state.update(
        {
            "host_age_weights": age_weights,
            "host_lgmet_weights": lgmet_weights,
            "host_ssp_weights": host_weights,
            "gal_sfr_table": base_sfh * sfh_scale,
            "gal_smh_table": base_smh * sfh_scale,
        }
    )
    return state


def _build_host_state(
    context: ModelContext,
    prior_config: dict[str, Any],
    *,
    full_output: bool = True,
    shared_gal_lgmet=None,
    redshift=None,
):
    """Dispatch to the configured host SFH model.

    Parameters
    ----------
    context : ModelContext
        Preloaded model context (data, templates, caches, and fit config).
    prior_config : dict[str, Any]
        Flat prior mapping keyed by NumPyro site name.
    full_output : bool
        If True, also return SSP weights and the scaled SFR/stellar-mass history tables.
    shared_gal_lgmet : float or jax.Array, optional
        Host metallicity in the SSP-grid coordinate, tied to the nebular gas
        metallicity (see ``_resolve_tied_metallicity``); None samples or fixes it
        independently.
    redshift : float or jax.Array, optional
        Source redshift; None uses ``context.fit_config.observation.redshift``.
    """
    model_name = str(context.fit_config.galaxy.host_sfh_model).lower()
    if model_name in {
        "delayed",
        "sfhdelayed",
        "delayed_tau",
        "delayed-tau",
        "delayed_burst",
        "sfhdelayed_burst",
        "delayed-burst",
    }:
        return _build_delayed_host(
            context,
            prior_config,
            full_output=full_output,
            shared_gal_lgmet=shared_gal_lgmet,
            redshift=redshift,
        )
    if model_name in {"diffstar", "dsps_diffstar"}:
        return _build_diffstar_host(
            context,
            prior_config,
            full_output=full_output,
            shared_gal_lgmet=shared_gal_lgmet,
            redshift=redshift,
        )
    raise ValueError("galaxy.host_sfh_model must be one of: 'delayed', 'delayed_burst', 'diffstar'.")


def _host_rest_on_basis(host_state: dict[str, Any], host_basis_jax):
    """Evaluate the sampled SSP mixture on an alternate wavelength basis.

    Parameters
    ----------
    host_state : dict[str, Any]
        Host state with ``formed_mass`` and ``host_ssp_weights`` (n_met, n_age).
    host_basis_jax : HostBasisJax
        SSP basis whose ``rest_llambda * rest_llambda_scale`` (n_met, n_age, n_wave) is in W/Angstrom per
        Msun.
    """
    return host_state["formed_mass"] * _contract_ssp_basis(
        host_state["host_ssp_weights"],
        host_basis_jax.rest_llambda,
        ((0, 1), (0, 1)),
        getattr(host_basis_jax, "rest_llambda_scale", 1.0),
    )


def _young_host_rest_on_basis(context: ModelContext, host_state: dict[str, Any], host_basis_jax):
    """Return the part of the SSP mixture younger than ``nebular.young_age_cut_myr``.

    Parameters
    ----------
    context : ModelContext
        Preloaded model context (data, templates, caches, and fit config).
    host_state : dict[str, Any]
        Host state with ``formed_mass`` and ``host_ssp_weights`` (n_met, n_age).
    host_basis_jax : HostBasisJax
        SSP basis to evaluate on (the SED grid or the spectral pixels).
    """
    cut_myr = float(context.fit_config.nebular.young_age_cut_myr)
    young_index = _young_age_indices(host_basis_jax, cut_myr)
    if young_index is not None:
        # Contract only the young ages instead of masking the full basis.
        return host_state["formed_mass"] * _contract_ssp_basis(
            host_state["host_ssp_weights"][:, young_index],
            host_basis_jax.rest_llambda[:, young_index],
            ((0, 1), (0, 1)),
            getattr(host_basis_jax, "rest_llambda_scale", 1.0),
        )
    age_myr = jnp.power(10.0, host_basis_jax.ssp_lg_age_gyr) * 1.0e3
    young = (age_myr <= cut_myr).astype(jnp.float64)
    return host_state["formed_mass"] * _contract_ssp_basis(
        host_state["host_ssp_weights"] * young[None, :],
        host_basis_jax.rest_llambda,
        ((0, 1), (0, 1)),
        getattr(host_basis_jax, "rest_llambda_scale", 1.0),
    )


def _empty_host_state(context: ModelContext):
    """Return zero-valued host placeholders for AGN-only fits.

    Parameters
    ----------
    context : ModelContext
        Preloaded model context (data, templates, caches, and fit config).
    """
    rest_wave = _np_to_jnp(context.rest_wave)
    ssp_lgmet = _np_to_jnp(context.ssp_data.ssp_lgmet)
    ssp_lg_age_gyr = _np_to_jnp(context.ssp_data.ssp_lg_age_gyr)
    gal_t_table = _np_to_jnp(context.gal_t_table)
    zero_host_weights = jnp.zeros((ssp_lgmet.shape[0], ssp_lg_age_gyr.shape[0]), dtype=jnp.float64)
    return {
        "host_rest": jnp.zeros_like(rest_wave),
        "host_age_weights": jnp.zeros_like(ssp_lg_age_gyr),
        "host_lgmet_weights": jnp.zeros_like(ssp_lgmet),
        "host_ssp_weights": zero_host_weights,
        "surviving_mass_fraction": jnp.asarray(0.0, dtype=jnp.float64),
        "formed_mass": jnp.asarray(0.0, dtype=jnp.float64),
        "sfh_scale": jnp.asarray(0.0, dtype=jnp.float64),
        "gal_lgmet": jnp.asarray(0.0, dtype=jnp.float64),
        "gal_lgmet_scatter": jnp.asarray(0.0, dtype=jnp.float64),
        "sfh_age_gyr": jnp.asarray(0.0, dtype=jnp.float64),
        "sfh_tau_gyr": jnp.asarray(0.0, dtype=jnp.float64),
        "gal_sfr_table": jnp.zeros_like(gal_t_table),
        "gal_smh_table": jnp.zeros_like(gal_t_table),
        "current_sfr": jnp.asarray(0.0, dtype=jnp.float64),
        "ssp_lg_age_gyr": ssp_lg_age_gyr,
        "ssp_lgmet": ssp_lgmet,
    }
