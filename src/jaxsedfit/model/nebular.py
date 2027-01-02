"""CIGALE-style nebular continuum and line emission of the host galaxy."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist

from ..context.build import ModelContext
from .line_profiles import _flux_conserving_line_gaussians
from .metallicity import _gal_lgmet_to_absolute_z
from .priors import _sample_log_positive_from_distribution, _sample_optional_truncnorm


def _interp_grid_axis(grid, value, *, log_scale: bool = False):
    """Return bracketing indices and interpolation weight for one template axis.

    Parameters
    ----------
    grid : jax.Array
        Monotonically increasing 1D template axis.
    value : float or jax.Array
        Value to bracket; clipped to the grid range.
    log_scale : bool
        Interpolate in log10 of the axis and value.
    """
    grid = jnp.asarray(grid, dtype=jnp.float64)
    x_grid = jnp.log10(jnp.maximum(grid, 1.0e-300)) if log_scale else grid
    x = jnp.log10(jnp.maximum(value, 1.0e-300)) if log_scale else jnp.asarray(value, dtype=jnp.float64)
    x = jnp.clip(x, x_grid[0], x_grid[-1])
    upper = jnp.clip(jnp.searchsorted(x_grid, x, side="right"), 1, grid.shape[0] - 1)
    lower = upper - 1
    x0 = x_grid[lower]
    x1 = x_grid[upper]
    weight = jnp.clip((x - x0) / jnp.maximum(x1 - x0, 1.0e-300), 0.0, 1.0)
    return lower, upper, weight


def _trilinear_nebular_grid(values, z_grid, logu_grid, ne_grid, zgas, logu, ne):
    """Interpolate a nebular template grid in log Z, log U, and log density.

    Parameters
    ----------
    values : jax.Array
        Template grid with leading axes (n_z, n_logu, n_ne, ...).
    z_grid : jax.Array
        Gas metallicity (absolute Z) grid, shape (n_z,).
    logu_grid : jax.Array
        log10 ionization-parameter grid, shape (n_logu,).
    ne_grid : jax.Array
        Electron-density grid in cm^-3, shape (n_ne,).
    zgas : float or jax.Array
        Gas metallicity (absolute Z); interpolated in log10.
    logu : float or jax.Array
        log10 ionization parameter.
    ne : float or jax.Array
        Electron density in cm^-3; interpolated in log10.
    """
    z0, z1, wz = _interp_grid_axis(z_grid, zgas, log_scale=True)
    u0, u1, wu = _interp_grid_axis(logu_grid, logu, log_scale=False)
    n0, n1, wn = _interp_grid_axis(ne_grid, ne, log_scale=True)

    c000 = values[z0, u0, n0]
    c001 = values[z0, u0, n1]
    c010 = values[z0, u1, n0]
    c011 = values[z0, u1, n1]
    c100 = values[z1, u0, n0]
    c101 = values[z1, u0, n1]
    c110 = values[z1, u1, n0]
    c111 = values[z1, u1, n1]

    c00 = c000 * (1.0 - wn) + c001 * wn
    c01 = c010 * (1.0 - wn) + c011 * wn
    c10 = c100 * (1.0 - wn) + c101 * wn
    c11 = c110 * (1.0 - wn) + c111 * wn
    c0 = c00 * (1.0 - wu) + c01 * wu
    c1 = c10 * (1.0 - wu) + c11 * wu
    return c0 * (1.0 - wz) + c1 * wz


def _cigale_nebular_correction(f_esc, f_dust):
    """CIGALE nebular escape/dust correction factor.

    Parameters
    ----------
    f_esc : float or jax.Array
        Fraction of Lyman-continuum photons escaping the galaxy.
    f_dust : float or jax.Array
        Fraction of Lyman-continuum photons absorbed by dust.
    """
    alpha_b = jnp.asarray(2.58e-19, dtype=jnp.float64)
    alpha_1 = jnp.asarray(1.54e-19, dtype=jnp.float64)
    escaped_or_dust = f_esc + f_dust
    return jnp.clip((1.0 - escaped_or_dust) / (1.0 + alpha_1 / alpha_b * escaped_or_dust), 0.0, 1.0)


def _stellar_transmission(wave, f_esc):
    """Fraction of stellar light left after ionizing gas and heating H II region dust."""
    return jnp.where(wave < 912.0, f_esc, 1.0)


def _build_nebular_components(
    context: ModelContext,
    host_state: dict[str, Any],
    host_rest,
    prior_config: dict[str, Any],
    *,
    build_line_sed: bool = True,
    shared_zgas=None,
):
    """Build CIGALE/GRAHSP-style host nebular absorption, lines, and continuum.

    Parameters
    ----------
    context : ModelContext
        Preloaded model context (data, templates, caches, and fit config).
    host_state : dict[str, Any]
        Host state from ``_build_host_state`` (formed mass and SSP weights).
    host_rest : jax.Array
        Intrinsic stellar host L_lambda in W/Angstrom, shape (n_wave,).
    prior_config : dict[str, Any]
        Flat prior mapping keyed by NumPyro site name.
    build_line_sed : bool
        If False, skip the nebular line SED (``lines_rest`` is zero); the line
        luminosities are still returned.
    shared_zgas : float or jax.Array, optional
        Absolute gas metallicity Z tied to the host metallicity; None uses the
        configured or sampled ``zgas``.
    """
    rest_wave = context.rest_wave_jax
    cfg = context.fit_config.nebular
    zeros = jnp.zeros_like(rest_wave)
    if not (context.fit_config.galaxy.fit_host and cfg.enabled):
        return {
            "absorption_rest": zeros,
            "lines_rest": zeros,
            "continuum_rest": zeros,
            "emission_rest": zeros,
            "dust_luminosity": jnp.asarray(0.0, dtype=jnp.float64),
            "n_ly_young": jnp.asarray(0.0, dtype=jnp.float64),
            "n_ly_old": jnp.asarray(0.0, dtype=jnp.float64),
            "ly_lum_young": jnp.asarray(0.0, dtype=jnp.float64),
            "ly_lum_old": jnp.asarray(0.0, dtype=jnp.float64),
            "logU": jnp.asarray(float(cfg.logU), dtype=jnp.float64),
            "zgas": (
                jnp.asarray(shared_zgas, dtype=jnp.float64)
                if shared_zgas is not None
                else jnp.asarray(
                    float(cfg.zgas)
                    if cfg.zgas is not None
                    else float(context.fit_config.galaxy.stellar_metallicity),
                    dtype=jnp.float64,
                )
            ),
            "ne": jnp.asarray(float(cfg.ne), dtype=jnp.float64),
            "f_esc": jnp.asarray(float(cfg.f_esc), dtype=jnp.float64),
            "f_dust": jnp.asarray(float(cfg.f_dust), dtype=jnp.float64),
            "lines_width": jnp.asarray(float(cfg.lines_width), dtype=jnp.float64),
            "line_scale": jnp.asarray(1.0, dtype=jnp.float64),
            "corr": jnp.asarray(0.0, dtype=jnp.float64),
            "line_lumin": jnp.zeros((1,), dtype=jnp.float64),
        }

    templates = context.nebular_templates_jax
    logu = _sample_optional_truncnorm(
        prior_config,
        "nebular_logU",
        float(cfg.logU),
        0.3,
        templates.logu_grid[0],
        templates.logu_grid[-1],
    )
    if shared_zgas is not None:
        zgas = shared_zgas
    else:
        default_zgas = float(cfg.zgas) if cfg.zgas is not None else None
        galaxy_cfg = context.fit_config.galaxy
        host_zgas = _gal_lgmet_to_absolute_z(
            host_state["gal_lgmet"],
            metallicity_coordinate=galaxy_cfg.ssp_metallicity_coordinate,
            solar_metallicity=galaxy_cfg.ssp_solar_metallicity,
        )
        zgas_default = host_zgas if default_zgas is None else jnp.asarray(default_zgas, dtype=jnp.float64)
        zgas = _sample_optional_truncnorm(
            prior_config,
            "nebular_zgas",
            float(default_zgas) if default_zgas is not None else float(context.fit_config.galaxy.stellar_metallicity),
            0.01,
            templates.z_grid[0],
            templates.z_grid[-1],
        )
        zgas = jnp.where(default_zgas is None and "nebular_zgas" not in prior_config, zgas_default, zgas)
    ne = _sample_optional_truncnorm(
        prior_config,
        "nebular_ne",
        float(cfg.ne),
        100.0,
        templates.ne_grid[0],
        templates.ne_grid[-1],
    )
    f_esc = _sample_optional_truncnorm(prior_config, "nebular_f_esc", float(cfg.f_esc), 0.1, 0.0, 1.0)
    default_remaining = max(1.0 - float(cfg.f_esc), 1.0e-12)
    default_f_dust_fraction = float(np.clip(float(cfg.f_dust) / default_remaining, 0.0, 1.0))
    f_dust_fraction = _sample_optional_truncnorm(
        prior_config,
        "nebular_f_dust_fraction",
        default_f_dust_fraction,
        0.1,
        0.0,
        1.0,
    )
    f_dust = jnp.maximum(1.0 - f_esc, 0.0) * f_dust_fraction
    lines_width = _sample_optional_truncnorm(
        prior_config,
        "nebular_lines_width",
        float(cfg.lines_width),
        100.0,
        1.0,
        1.0e5,
    )
    if "log_nebular_line_scale" in prior_config:
        line_scale = _sample_log_positive_from_distribution(
            prior_config,
            value_key="nebular_line_scale",
            log_key="log_nebular_line_scale",
            default_distribution=dist.Normal(0.0, 0.5),
        )
    else:
        line_scale = jnp.asarray(1.0, dtype=jnp.float64)

    weights = host_state["formed_mass"] * host_state["host_ssp_weights"]
    young_mask = (jnp.power(10.0, context.host_basis_jax.ssp_lg_age_gyr) * 1.0e3) <= float(cfg.young_age_cut_myr)
    young_mask_2d = young_mask[None, :]
    old_mask_2d = ~young_mask_2d
    n_basis = context.host_basis_jax.n_ly_per_msun
    l_basis = context.host_basis_jax.ly_lum_per_msun
    n_ly_young = jnp.sum(weights * n_basis * young_mask_2d)
    n_ly_old = jnp.sum(weights * n_basis * old_mask_2d)
    ly_lum_young = jnp.sum(weights * l_basis * young_mask_2d)
    ly_lum_old = jnp.sum(weights * l_basis * old_mask_2d)
    n_ly_total = jnp.clip(n_ly_young + n_ly_old, 0.0, 1.0e300)
    ly_lum_total = jnp.clip(ly_lum_young + ly_lum_old, 0.0, 1.0e300)

    corr = _cigale_nebular_correction(f_esc, f_dust)
    rest_templates = context.nebular_rest_templates_jax
    continuum_per_photon = _trilinear_nebular_grid(
        rest_templates.continuum_lumin_per_a_per_photon,
        templates.z_grid,
        templates.logu_grid,
        templates.ne_grid,
        zgas,
        logu,
        ne,
    )
    line_lumin_per_photon = _trilinear_nebular_grid(
        templates.line_lumin_per_photon,
        templates.z_grid,
        templates.logu_grid,
        templates.ne_grid,
        zgas,
        logu,
        ne,
    )
    continuum_rest = continuum_per_photon * n_ly_total * corr
    line_lumin = line_lumin_per_photon * n_ly_total * corr
    if not build_line_sed:
        lines_rest = zeros
    elif context.fixed_nebular_line_profile_jax is not None:
        lines_rest = context.fixed_nebular_line_profile_jax * n_ly_total * corr
    elif rest_templates.line_profile_per_photon is not None:
        line_profile_per_photon = _trilinear_nebular_grid(
            rest_templates.line_profile_per_photon,
            templates.z_grid,
            templates.logu_grid,
            templates.ne_grid,
            zgas,
            logu,
            ne,
        )
        lines_rest = line_profile_per_photon * n_ly_total * corr
    else:
        lines_rest = _flux_conserving_line_gaussians(rest_wave, templates.line_wave_a, line_lumin, lines_width)
    emission_scale = jnp.asarray(1.0 if cfg.emission else 0.0, dtype=jnp.float64)
    line_lumin = line_lumin * emission_scale * line_scale
    lines_rest = lines_rest * emission_scale * line_scale
    continuum_rest = continuum_rest * emission_scale
    absorption_rest = -host_rest * (1.0 - _stellar_transmission(rest_wave, f_esc))
    return {
        "absorption_rest": absorption_rest,
        "lines_rest": lines_rest,
        "continuum_rest": continuum_rest,
        "emission_rest": lines_rest + continuum_rest,
        "dust_luminosity": ly_lum_total * f_dust,
        "n_ly_young": n_ly_young,
        "n_ly_old": n_ly_old,
        "ly_lum_young": ly_lum_young,
        "ly_lum_old": ly_lum_old,
        "logU": logu,
        "zgas": zgas,
        "ne": ne,
        "f_esc": f_esc,
        "f_dust": f_dust,
        "f_dust_fraction": f_dust_fraction,
        "lines_width": lines_width,
        "line_scale": line_scale,
        "corr": corr,
        "line_lumin": line_lumin,
    }
