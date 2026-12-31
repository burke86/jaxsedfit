"""Stellar and nebular metallicity coordinates and SSP metallicity weights."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from dsps.sed.metallicity_weights import calc_lgmet_weights_from_lognormal_mdf

from ..context.build import ModelContext
from .constants import DSPS_SOLAR_METALLICITY
from .priors import _sample_bounded_normal, _sample_optional_truncnorm, _sample_positive_distribution


def _ssp_lgmet_solar_offset(
    ssp_lgmet,
    metallicity_coordinate: str = "absolute_log10_z",
    solar_metallicity: float = DSPS_SOLAR_METALLICITY,
):
    """Return the declared solar-metallicity offset of an SSP grid.

    Parameters
    ----------
    ssp_lgmet : jax.Array
        SSP metallicity grid, shape (n_met,); unused, kept for API compatibility.
    metallicity_coordinate : str
        Metallicity coordinate of the SSP grid: ``"absolute_log10_z"`` or
        ``"log10_z_over_zsun"``.
    solar_metallicity : float
        Absolute solar metallicity Z of the SSP library.
    """
    del ssp_lgmet
    coordinate = str(metallicity_coordinate).strip().lower()
    if coordinate == "absolute_log10_z":
        return jnp.log10(jnp.asarray(solar_metallicity, dtype=jnp.float64))
    if coordinate == "log10_z_over_zsun":
        return jnp.asarray(0.0, dtype=jnp.float64)
    raise ValueError(f"Unsupported SSP metallicity coordinate: {metallicity_coordinate!r}.")


def _gal_lgmet_to_absolute_z(
    gal_lgmet,
    ssp_lgmet=None,
    metallicity_coordinate: str = "absolute_log10_z",
    solar_metallicity: float = DSPS_SOLAR_METALLICITY,
):
    """Convert galaxy metallicity from the SSP-grid convention to absolute Z.

    Parameters
    ----------
    gal_lgmet : float or jax.Array
        Galaxy log10 metallicity in the SSP-grid coordinate.
    ssp_lgmet : jax.Array
        SSP metallicity grid, shape (n_met,); unused, kept for API compatibility.
    metallicity_coordinate : str
        Metallicity coordinate of the SSP grid: ``"absolute_log10_z"`` or
        ``"log10_z_over_zsun"``.
    solar_metallicity : float
        Absolute solar metallicity Z of the SSP library.
    """
    gal_lgmet = jnp.asarray(gal_lgmet, dtype=jnp.float64)
    del ssp_lgmet
    coordinate = str(metallicity_coordinate).strip().lower()
    if coordinate == "absolute_log10_z":
        absolute_logz = gal_lgmet
    elif coordinate == "log10_z_over_zsun":
        absolute_logz = gal_lgmet + jnp.log10(jnp.asarray(solar_metallicity, dtype=jnp.float64))
    else:
        raise ValueError(f"Unsupported SSP metallicity coordinate: {metallicity_coordinate!r}.")
    return jnp.power(10.0, absolute_logz)


def _absolute_z_to_gal_lgmet(
    metallicity,
    *,
    metallicity_coordinate: str = "absolute_log10_z",
    solar_metallicity: float = DSPS_SOLAR_METALLICITY,
):
    """Convert an absolute metal mass fraction to the SSP-grid coordinate."""
    metallicity = jnp.maximum(jnp.asarray(metallicity, dtype=jnp.float64), 1.0e-30)
    coordinate = str(metallicity_coordinate).strip().lower()
    if coordinate == "absolute_log10_z":
        return jnp.log10(metallicity)
    if coordinate == "log10_z_over_zsun":
        return jnp.log10(metallicity / jnp.asarray(solar_metallicity, dtype=jnp.float64))
    raise ValueError(f"Unsupported SSP metallicity coordinate: {metallicity_coordinate!r}.")


def _resolve_tied_metallicity(context: ModelContext, prior_config: dict[str, Any]):
    """Return one shared absolute Z and SSP-coordinate Z when tying is enabled.

    An explicit stellar-metallicity prior takes precedence as the shared
    parameter. Otherwise an explicit nebular-metallicity prior is sampled.
    With neither prior, the configured nebular value is fixed and propagated
    to the host; if it is ``None``, the configured stellar value is used.
    """
    galaxy_cfg = context.fit_config.galaxy
    if not (galaxy_cfg.fit_host and galaxy_cfg.tie_stellar_nebular_metallicity):
        return None, None

    ssp_lgmet = context.host_basis_jax.ssp_lgmet
    if "gal_lgmet" in prior_config:
        gal_lgmet = _sample_bounded_normal(
            prior_config,
            "gal_lgmet",
            _absolute_z_to_gal_lgmet(
                galaxy_cfg.stellar_metallicity,
                metallicity_coordinate=galaxy_cfg.ssp_metallicity_coordinate,
                solar_metallicity=galaxy_cfg.ssp_solar_metallicity,
            ),
            0.5,
            jnp.min(ssp_lgmet),
            jnp.max(ssp_lgmet),
        )
        shared_z = _gal_lgmet_to_absolute_z(
            gal_lgmet,
            metallicity_coordinate=galaxy_cfg.ssp_metallicity_coordinate,
            solar_metallicity=galaxy_cfg.ssp_solar_metallicity,
        )
        return shared_z, gal_lgmet

    nebular_cfg = context.fit_config.nebular
    default_z = (
        float(nebular_cfg.zgas)
        if nebular_cfg.zgas is not None
        else float(galaxy_cfg.stellar_metallicity)
    )
    if "nebular_zgas" in prior_config:
        templates = context.nebular_templates_jax
        shared_z = _sample_optional_truncnorm(
            prior_config,
            "nebular_zgas",
            default_z,
            0.01,
            templates.z_grid[0],
            templates.z_grid[-1],
        )
    else:
        shared_z = jnp.asarray(default_z, dtype=jnp.float64)
    gal_lgmet = _absolute_z_to_gal_lgmet(
        shared_z,
        metallicity_coordinate=galaxy_cfg.ssp_metallicity_coordinate,
        solar_metallicity=galaxy_cfg.ssp_solar_metallicity,
    )
    return shared_z, gal_lgmet


def _default_gal_lgmet_loc(
    ssp_lgmet,
    metallicity_coordinate: str = "absolute_log10_z",
    solar_metallicity: float = DSPS_SOLAR_METALLICITY,
):
    """Default galaxy metallicity center in the SSP grid's metallicity convention.

    Parameters
    ----------
    ssp_lgmet : jax.Array
        SSP log10 metallicity grid, shape (n_met,); bounds the result.
    metallicity_coordinate : str
        Metallicity coordinate of the SSP grid: ``"absolute_log10_z"`` or
        ``"log10_z_over_zsun"``.
    solar_metallicity : float
        Absolute solar metallicity Z of the SSP library.
    """
    ssp_lgmet = jnp.asarray(ssp_lgmet, dtype=jnp.float64)
    loc = _ssp_lgmet_solar_offset(ssp_lgmet, metallicity_coordinate, solar_metallicity) - 0.3
    return jnp.clip(loc, jnp.nanmin(ssp_lgmet), jnp.nanmax(ssp_lgmet))


def _lgmet_weights(gal_lgmet, gal_lgmet_scatter, ssp_lgmet):
    """SSP metallicity weights for a lognormal metallicity distribution.

    With zero scatter, DSPS puts all the weight in the single grid bin containing
    ``gal_lgmet``, which snaps an off-grid metallicity to its bin and gives a zero
    (or NaN) gradient. Zero scatter instead interpolates linearly in log Z between
    the two neighboring grid points, clipped to the grid.

    Parameters
    ----------
    gal_lgmet : float or jax.Array
        Center of the metallicity distribution, in the SSP metallicity coordinate.
    gal_lgmet_scatter : float or jax.Array
        Lognormal scatter in dex; zero means a single metallicity.
    ssp_lgmet : jax.Array
        Increasing SSP metallicity grid.
    """
    ssp_lgmet = jnp.asarray(ssp_lgmet, dtype=jnp.float64)
    if ssp_lgmet.shape[0] < 2:
        return jnp.ones_like(ssp_lgmet)
    gal_lgmet = jnp.asarray(gal_lgmet, dtype=jnp.float64)
    scatter = jnp.asarray(gal_lgmet_scatter, dtype=jnp.float64)
    x = jnp.clip(gal_lgmet, ssp_lgmet[0], ssp_lgmet[-1])
    lo = jnp.clip(jnp.searchsorted(ssp_lgmet, x, side="right") - 1, 0, ssp_lgmet.shape[0] - 2)
    frac = (x - ssp_lgmet[lo]) / (ssp_lgmet[lo + 1] - ssp_lgmet[lo])
    interpolated = jnp.zeros_like(ssp_lgmet).at[lo].add(1.0 - frac).at[lo + 1].add(frac)
    has_scatter = scatter > 0.0
    # Keep the DSPS branch finite at zero scatter so its gradient does not leak through.
    lognormal = calc_lgmet_weights_from_lognormal_mdf(gal_lgmet, jnp.where(has_scatter, scatter, 1.0), ssp_lgmet)
    return jnp.where(has_scatter, lognormal, interpolated)


def _host_metallicity_parameters(
    context: ModelContext,
    prior_config: dict[str, Any],
    shared_gal_lgmet=None,
):
    """Return host mean metallicity and MDF scatter under the configured policy."""
    galaxy_cfg = context.fit_config.galaxy
    ssp_lgmet = context.host_basis_jax.ssp_lgmet
    if shared_gal_lgmet is not None:
        gal_lgmet = shared_gal_lgmet
    elif "gal_lgmet" in prior_config:
        gal_lgmet = _sample_bounded_normal(
            prior_config,
            "gal_lgmet",
            _absolute_z_to_gal_lgmet(
                galaxy_cfg.stellar_metallicity,
                metallicity_coordinate=galaxy_cfg.ssp_metallicity_coordinate,
                solar_metallicity=galaxy_cfg.ssp_solar_metallicity,
            ),
            0.5,
            jnp.min(ssp_lgmet),
            jnp.max(ssp_lgmet),
        )
    else:
        gal_lgmet = _absolute_z_to_gal_lgmet(
            galaxy_cfg.stellar_metallicity,
            metallicity_coordinate=galaxy_cfg.ssp_metallicity_coordinate,
            solar_metallicity=galaxy_cfg.ssp_solar_metallicity,
        )

    if "gal_lgmet_scatter" in prior_config or "log_gal_lgmet_scatter" in prior_config:
        gal_lgmet_scatter = _sample_positive_distribution(
            prior_config,
            value_key="gal_lgmet_scatter",
            log_key="log_gal_lgmet_scatter",
            default_value_distribution=dist.LogNormal(np.log(0.15), 0.8),
            default_log_distribution=dist.Normal(np.log(0.15), 0.8),
            default_to_log=True,
        )
    else:
        gal_lgmet_scatter = jnp.asarray(galaxy_cfg.stellar_metallicity_scatter, dtype=jnp.float64)
    return gal_lgmet, gal_lgmet_scatter


def _fixed_metallicity_host_basis(context: ModelContext, prior_config: dict[str, Any], host_basis_jax=None):
    """Return the host SSP basis pre-summed over metallicity when no metallicity is sampled.

    With the configured (unsampled) metallicity and MDF scatter the metallicity weights are
    constants, so contracting the (n_met, n_age, n_wave) basis on every evaluation is wasted
    work. Returns the normalized-weight sum over metallicity, shape (n_age, n_wave), evaluated
    once at trace time, or ``None`` when any metallicity parameter is sampled.
    """
    sampled = {"gal_lgmet", "gal_lgmet_scatter", "log_gal_lgmet_scatter"}
    galaxy_cfg = context.fit_config.galaxy
    tied = bool(getattr(galaxy_cfg, "fit_host", True) and getattr(galaxy_cfg, "tie_stellar_nebular_metallicity", False))
    if tied:
        sampled.add("nebular_zgas")
    if any(key in prior_config for key in sampled):
        return None
    with jax.ensure_compile_time_eval():
        shared_gal_lgmet = _resolve_tied_metallicity(context, prior_config)[1] if tied else None
        gal_lgmet, gal_lgmet_scatter = _host_metallicity_parameters(context, prior_config, shared_gal_lgmet)
        lgmet_weights = _lgmet_weights(
            gal_lgmet, gal_lgmet_scatter, context.host_basis_jax.ssp_lgmet
        )
        lgmet_weights = lgmet_weights / jnp.maximum(jnp.sum(lgmet_weights), 1.0e-30)
        basis = (context.host_basis_jax if host_basis_jax is None else host_basis_jax).rest_llambda
        return jnp.tensordot(
            jnp.asarray(lgmet_weights, dtype=jnp.float64), jnp.asarray(basis, dtype=jnp.float64), axes=(0, 0)
        )
