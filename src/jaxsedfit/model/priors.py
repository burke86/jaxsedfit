"""Prior lookup and sampling helpers for the NumPyro SED model."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist

from ..context.build import ModelContext
from ..spectral.reparameterization import SplitNormal, TruncatedSplitNormal
from .utils import _np_to_jnp


def _prior_distribution(prior_config: dict[str, Any], key: str, default_distribution):
    """Read a NumPyro distribution-like prior from the flat prior mapping.

    Parameters
    ----------
    prior_config : dict[str, Any]
        Flat prior mapping keyed by NumPyro site name.
    key : str
        Prior key (site name) to look up.
    default_distribution : numpyro distribution
        Distribution returned when ``key`` is absent or unrecognised.
    """
    cfg = prior_config.get(key, None)
    if cfg is None:
        return default_distribution
    if isinstance(cfg, dist.Distribution):
        return cfg
    if isinstance(cfg, (tuple, list)) and len(cfg) >= 2:
        return dist.Normal(jnp.asarray(cfg[0], dtype=jnp.float64), jnp.maximum(jnp.asarray(cfg[1], dtype=jnp.float64), 1.0e-6))
    if not isinstance(cfg, dict):
        return default_distribution

    default_name = default_distribution.__class__.__name__
    family = str(cfg.get("dist", cfg.get("family", default_name))).lower()
    if family in {"normal", "gaussian"}:
        loc = jnp.asarray(cfg.get("loc", 0.0), dtype=jnp.float64)
        scale = jnp.maximum(jnp.asarray(cfg.get("scale", 1.0), dtype=jnp.float64), 1.0e-6)
        return dist.Normal(loc, scale)
    if family == "truncatedsplitnormal":
        return TruncatedSplitNormal(
            cfg["loc"], cfg["scale_low"], cfg["scale_high"], low=cfg["low"], high=cfg["high"]
        )
    if family == "splitnormal":
        return SplitNormal(cfg.get("loc", 0.0), cfg.get("scale_low", 1.0), cfg.get("scale_high", 1.0))
    if family in {"truncatednormal", "truncated_normal", "truncnormal", "truncnorm"}:
        loc = jnp.asarray(cfg.get("loc", 0.0), dtype=jnp.float64)
        scale = jnp.maximum(jnp.asarray(cfg.get("scale", 1.0), dtype=jnp.float64), 1.0e-6)
        low = jnp.asarray(cfg.get("low", -jnp.inf), dtype=jnp.float64)
        high = jnp.asarray(cfg.get("high", jnp.inf), dtype=jnp.float64)
        return dist.TruncatedNormal(loc, scale, low=low, high=high)
    if family in {"lognormal", "log-normal", "log_normal"}:
        loc = jnp.asarray(cfg.get("loc", 0.0), dtype=jnp.float64)
        scale = jnp.maximum(jnp.asarray(cfg.get("scale", 1.0), dtype=jnp.float64), 1.0e-6)
        return dist.LogNormal(loc, scale)
    if family in {"halfnormal", "half_normal"}:
        scale = jnp.maximum(jnp.asarray(cfg.get("scale", 1.0), dtype=jnp.float64), 1.0e-6)
        return dist.HalfNormal(scale)
    if family in {"student_t", "studentt", "t"}:
        df = jnp.maximum(jnp.asarray(cfg.get("df", 5.0), dtype=jnp.float64), 1.0e-6)
        loc = jnp.asarray(cfg.get("loc", 0.0), dtype=jnp.float64)
        scale = jnp.maximum(jnp.asarray(cfg.get("scale", 1.0), dtype=jnp.float64), 1.0e-6)
        return dist.StudentT(df=df, loc=loc, scale=scale)
    if family in {"uniform", "flat"}:
        low = jnp.asarray(cfg.get("low", 0.0), dtype=jnp.float64)
        high = jnp.asarray(cfg.get("high", 1.0), dtype=jnp.float64)
        lo = jnp.minimum(low, high)
        hi = jnp.maximum(jnp.maximum(low, high), lo + 1.0e-6)
        return dist.Uniform(lo, hi)
    if family in {"exponential", "exp"}:
        scale = jnp.maximum(jnp.asarray(cfg.get("scale", 1.0), dtype=jnp.float64), 1.0e-30)
        return dist.Exponential(1.0 / scale)
    return default_distribution


def _sample_prior(prior_config: dict[str, Any], key: str, default_distribution):
    """Sample a scalar site from a configured distribution or a default.

    Parameters
    ----------
    prior_config : dict[str, Any]
        Flat prior mapping keyed by NumPyro site name.
    key : str
        NumPyro site name, also used as the prior key.
    default_distribution : numpyro distribution
        Distribution used when ``key`` is not configured.
    """
    return numpyro.sample(key, _prior_distribution(prior_config, key, default_distribution))


def _sample_log_positive_from_distribution(
    prior_config: dict[str, Any],
    *,
    value_key: str,
    log_key: str,
    default_distribution,
):
    """Sample a log-parameter from a distribution and expose its physical value.

    Parameters
    ----------
    prior_config : dict[str, Any]
        Flat prior mapping keyed by NumPyro site name.
    value_key : str
        Deterministic site name for the physical (exponentiated) value.
    log_key : str
        Sample site name for the natural-log parameter.
    default_distribution : numpyro distribution
        Default prior on the natural-log parameter.
    """
    log_value = numpyro.sample(log_key, _prior_distribution(prior_config, log_key, default_distribution))
    value = jnp.exp(log_value)
    numpyro.deterministic(value_key, value)
    return value


def _sample_positive_distribution(
    prior_config: dict[str, Any],
    *,
    value_key: str,
    log_key: str,
    default_value_distribution,
    default_log_distribution,
    default_to_log: bool = False,
):
    """Sample a positive parameter, honoring either physical or log prior keys.

    Parameters
    ----------
    prior_config : dict[str, Any]
        Flat prior mapping keyed by NumPyro site name.
    value_key : str
        Site name for the physical positive parameter.
    log_key : str
        Site name for its natural-log parameterization.
    default_value_distribution : numpyro distribution
        Default prior on the physical value.
    default_log_distribution : numpyro distribution
        Default prior on the natural-log value.
    default_to_log : bool
        Sample in natural log when neither key is configured.
    """
    if log_key in prior_config:
        return _sample_log_positive_from_distribution(
            prior_config,
            value_key=value_key,
            log_key=log_key,
            default_distribution=default_log_distribution,
        )
    if value_key not in prior_config and default_to_log:
        return _sample_log_positive_from_distribution(
            prior_config,
            value_key=value_key,
            log_key=log_key,
            default_distribution=default_log_distribution,
        )
    return _sample_prior(prior_config, value_key, default_value_distribution)


def _sample_positive(
    prior_config: dict[str, Any],
    *,
    value_key: str,
    log_key: str,
    default_value: float,
    default_log_scale: float,
    default_family: str = "lognormal",
):
    """Sample a positive parameter with an explicit prior family.

    ``prior_config[value_key]["family"]`` or ``["dist"]`` may be one of
    ``"exponential"`` or ``"lognormal"``. A direct ``prior_config[log_key]``
    override always selects the log-normal parameterization.

    Parameters
    ----------
    prior_config : dict[str, Any]
        Flat prior mapping keyed by NumPyro site name.
    value_key : str
        Site name for the physical positive parameter.
    log_key : str
        Site name for its natural-log parameterization.
    default_value : float
        Default median (log-normal) or mean (exponential) of the parameter.
    default_log_scale : float
        Default log-normal width in natural-log units.
    default_family : str
        Default prior family, ``"lognormal"`` or ``"exponential"``.
    """
    cfg = prior_config.get(value_key, None)
    family = default_family
    if isinstance(cfg, dist.Distribution):
        family = cfg.__class__.__name__.lower()
    if isinstance(cfg, dict):
        family = str(cfg.get("family", cfg.get("dist", family))).lower()
    if log_key in prior_config:
        family = "lognormal"

    if family in {"exponential", "exp"}:
        return _sample_prior(prior_config, value_key, dist.Exponential(1.0 / max(default_value, 1.0e-30)))
    if family in {"lognormal", "log-normal", "log_normal", "normal_log"}:
        if isinstance(cfg, (dict, dist.LogNormal)):
            return _sample_prior(
                prior_config,
                value_key,
                dist.LogNormal(np.log(max(default_value, 1.0e-30)), default_log_scale),
            )
        return _sample_log_positive_from_distribution(
            prior_config,
            value_key=value_key,
            log_key=log_key,
            default_distribution=dist.Normal(np.log(max(default_value, 1.0e-30)), default_log_scale),
        )
    raise ValueError(
        f"prior_config[{value_key!r}] family must be one of: "
        "'exponential', 'lognormal'."
    )

def _sample_bounded_normal(prior_config: dict[str, Any], key: str, default: float, scale: float, low, high):
    """Sample a Normal-like prior truncated to model support.

    Parameters
    ----------
    prior_config : dict[str, Any]
        Flat prior mapping keyed by NumPyro site name.
    key : str
        NumPyro site name, also used as the prior key.
    default : float
        Default prior location.
    scale : float
        Default prior standard deviation.
    low : float or jax.Array
        Lower bound of the model support.
    high : float or jax.Array
        Upper bound of the model support.
    """
    cfg = prior_config.get(key, None)
    loc = default
    prior_scale = scale
    prior_low = low
    prior_high = high
    if isinstance(cfg, (tuple, list)) and len(cfg) >= 2:
        loc, prior_scale = cfg[:2]
    elif isinstance(cfg, dist.Distribution) and cfg.__class__.__name__ in {
        "TruncatedNormal", "TwoSidedTruncatedDistribution"
    }:
        base = getattr(cfg, "base_dist", cfg)
        loc, prior_scale = base.loc, base.scale
        prior_low = jnp.maximum(jnp.asarray(low, dtype=jnp.float64), jnp.asarray(cfg.low, dtype=jnp.float64))
        prior_high = jnp.minimum(jnp.asarray(high, dtype=jnp.float64), jnp.asarray(cfg.high, dtype=jnp.float64))
    elif isinstance(cfg, dist.Normal):
        loc, prior_scale = cfg.loc, cfg.scale
    elif isinstance(cfg, dist.Distribution):
        raise ValueError(f"prior_config[{key!r}] must be Normal-like to enforce bounded model support.")
    elif isinstance(cfg, dict):
        family = str(cfg.get("dist", cfg.get("family", "normal"))).lower()
        if family not in {"normal", "gaussian", "truncatednormal", "truncated_normal", "truncnormal", "truncnorm"}:
            raise ValueError(f"prior_config[{key!r}] must be Normal-like to enforce bounded model support.")
        loc = cfg.get("loc", default)
        prior_scale = cfg.get("scale", scale)
        if family not in {"normal", "gaussian"}:
            prior_low = jnp.maximum(jnp.asarray(low, dtype=jnp.float64), jnp.asarray(cfg.get("low", low), dtype=jnp.float64))
            prior_high = jnp.minimum(jnp.asarray(high, dtype=jnp.float64), jnp.asarray(cfg.get("high", high), dtype=jnp.float64))
    prior_low = jnp.asarray(prior_low, dtype=jnp.float64)
    prior_high = jnp.asarray(prior_high, dtype=jnp.float64)
    return numpyro.sample(
        key,
        dist.TruncatedNormal(
            jnp.asarray(loc, dtype=jnp.float64),
            jnp.maximum(jnp.asarray(prior_scale, dtype=jnp.float64), 1.0e-6),
            low=prior_low,
            high=prior_high,
        ),
    )


def _sample_optional_truncnorm(prior_config: dict[str, Any], key: str, default: float, scale: float, low, high):
    """Return a fixed default unless a bounded Normal-like prior is configured."""
    if key not in prior_config:
        return jnp.asarray(default, dtype=jnp.float64)
    return _sample_bounded_normal(prior_config, key, default, scale, low, high)


def _sample_log_stellar_mass(prior_config: dict[str, Any]):
    """Sample stellar mass with a less top-heavy default prior.

    By default this uses a heavy-tailed Student-t prior centered lower than the
    original Normal(10.5, 2.5) benchmark default. Existing Normal-like
    overrides with only ``loc`` and ``scale`` are still supported.

    Parameters
    ----------
    prior_config : dict[str, Any]
        Flat prior mapping keyed by NumPyro site name.
    """
    return _sample_prior(prior_config, "log_stellar_mass", dist.StudentT(df=5.0, loc=10.0, scale=2.0))


def _sample_redshift(context: ModelContext, prior_config: dict[str, Any], cfg) -> jnp.ndarray:
    """Sample redshift from either the legacy Gaussian prior or a tabulated p(z).

    Parameters
    ----------
    context : ModelContext
        Preloaded model context (data, templates, caches, and fit config).
    prior_config : dict[str, Any]
        Flat prior mapping; an optional ``redshift_pdf`` entry supplies a tabulated
        p(z).
    cfg : FitConfig
        Fit configuration (normally ``context.fit_config``).
    """
    redshift_pdf = prior_config.get("redshift_pdf")
    if redshift_pdf is None:
        return numpyro.sample(
            "redshift",
            dist.TruncatedNormal(
                cfg.observation.redshift,
                max(cfg.observation.redshift_err, 1e-3),
                low=1.0e-8,
            ),
        )

    z_grid = np.asarray(redshift_pdf["z_grid"], dtype=float)
    pdf = np.asarray(redshift_pdf["pdf"], dtype=float)
    pdf_norm = pdf / max(float(np.trapezoid(pdf, z_grid)), 1.0e-300)
    z_grid_jnp = _np_to_jnp(z_grid)
    pdf_jnp = _np_to_jnp(pdf_norm)
    redshift = numpyro.sample(
        "redshift",
        dist.Uniform(
            low=float(z_grid[0]),
            high=float(z_grid[-1]),
        ),
    )
    pz_val = jnp.interp(redshift, z_grid_jnp, pdf_jnp, left=0.0, right=0.0)
    numpyro.factor("redshift_pdf_prior", jnp.log(jnp.clip(pz_val, 1.0e-300, None)))
    return redshift
