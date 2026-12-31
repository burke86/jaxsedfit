"""Photometric and spectroscopic likelihoods."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpyro.distributions as dist

from .agn_variability import _agn_variability_nev


SDSS_MEAN_FILTERS = frozenset(f"{band}_sdss" for band in "ugriz")


def _chi2_upper_limit(obs_fluxes, model_fluxes, total_variance):
    """Return the one-sided chi-square contribution for upper limits.

    Parameters
    ----------
    obs_fluxes : jax.Array
        Upper-limit flux values in mJy.
    model_fluxes : jax.Array
        Model fluxes in mJy.
    total_variance : jax.Array
        Total variance in mJy^2.
    """
    z = (obs_fluxes - model_fluxes) / jnp.sqrt(2.0 * jnp.maximum(total_variance, 1e-60))
    return -2.0 * jnp.log(0.5 * (1.0 + jax.scipy.special.erf(z)) + 1e-300)


def photometric_loglike(
    pred_fluxes,
    obs_fluxes,
    obs_errors,
    upper_limits,
    data_mask,
    systematics_width,
    likelihood_family,
    student_t_df,
    agn_component,
    agn_bol_lum_w,
    agn_nev,
    variability_uncertainty,
    attenuation_model_uncertainty,
    transmitted_fraction,
    lyman_break_uncertainty,
    filter_wavelength,
    redshift,
    nebular_line_component=None,
    local_nebular_line_uncertainty_dex=0.0,
    agn_systematics_width=0.0,
    return_diagnostics=False,
    variability_component=None,
    filter_names=(),
    s_sdss=None,
):
    """Evaluate the broadband photometric log-likelihood for one model state.

    Parameters
    ----------
    pred_fluxes : jax.Array
        Model band fluxes in mJy, shape (n_filters,).
    obs_fluxes : jax.Array
        Observed fluxes (or upper-limit values) in mJy, shape (n_filters,).
    obs_errors : jax.Array
        1-sigma flux uncertainties in mJy, shape (n_filters,).
    upper_limits : jax.Array
        Boolean mask of censored (upper-limit) bands, shape (n_filters,).
    data_mask : jax.Array
        Boolean mask of detected bands used in the likelihood, shape (n_filters,).
    systematics_width : float or jax.Array
        Fractional systematic error, scaled by the observed flux.
    likelihood_family : str
        Sampling distribution: ``"gaussian"`` or ``"student_t"``.
    student_t_df : float or jax.Array
        Student-t degrees of freedom.
    agn_component : jax.Array
        AGN model band fluxes in mJy for variability/AGN systematics, shape
        (n_filters,).
    agn_bol_lum_w : float or jax.Array
        AGN bolometric luminosity in W.
    agn_nev : float or jax.Array
        Cap on the AGN normalized excess variance.
    variability_uncertainty : bool
        Add the AGN variability variance term.
    attenuation_model_uncertainty : bool
        Add the attenuation-model variance term.
    transmitted_fraction : jax.Array
        Bandwise attenuated-to-intrinsic flux ratio, shape (n_filters,).
    lyman_break_uncertainty : bool
        Inflate bands with rest effective wavelength < 1500 Angstrom.
    filter_wavelength : jax.Array
        Observed-frame filter effective wavelengths in Angstrom, shape (n_filters,).
    redshift : float or jax.Array
        Source redshift.
    nebular_line_component : jax.Array or None
        Local nebular-line band fluxes in mJy, or None to skip that term.
    local_nebular_line_uncertainty_dex : float
        Fractional nebular-line flux uncertainty in dex.
    agn_systematics_width : float or jax.Array
        Fractional AGN model-mismatch coefficient in the GRAHSP systematic
        error term.
    return_diagnostics : bool, optional
        If True, also return standardized-residual chi-square diagnostics.
        These diagnostics exclude censored upper limits and use the effective
        variance constructed by this likelihood.
    variability_component : jax.Array, optional
        Band fluxes whose square, times the normalized excess variance, gives the
        variability variance. Defaults to ``agn_component`` (the legacy gray term).
    filter_names : sequence of str
        Ordered filter identifiers for identifying SDSS mean fluxes.
    s_sdss : float or jax.Array, optional
        Fitted fractional total-flux error, required for SDSS mean fluxes.
    """
    pred_fluxes = jnp.asarray(pred_fluxes, dtype=jnp.float64)
    obs_fluxes = jnp.asarray(obs_fluxes, dtype=jnp.float64)
    obs_errors = jnp.asarray(obs_errors, dtype=jnp.float64)
    agn_component = jnp.asarray(agn_component, dtype=jnp.float64)
    variability_component = (
        agn_component
        if variability_component is None
        else jnp.asarray(variability_component, dtype=jnp.float64)
    )
    transmitted_fraction = jnp.asarray(transmitted_fraction, dtype=jnp.float64)
    active = jnp.asarray(data_mask, dtype=bool) | jnp.asarray(upper_limits, dtype=bool)
    input_valid = (
        jnp.isfinite(pred_fluxes)
        & jnp.isfinite(obs_fluxes)
        & jnp.isfinite(obs_errors)
        & (obs_errors > 0.0)
    )
    auxiliary_valid = jnp.ones_like(input_valid)
    if variability_uncertainty:
        auxiliary_valid = auxiliary_valid & jnp.isfinite(agn_component) & jnp.isfinite(variability_component)
    if attenuation_model_uncertainty:
        auxiliary_valid = auxiliary_valid & jnp.isfinite(transmitted_fraction)
    if nebular_line_component is not None:
        auxiliary_valid = auxiliary_valid & jnp.isfinite(jnp.asarray(nebular_line_component, dtype=jnp.float64))

    pred_fluxes = jnp.nan_to_num(pred_fluxes, nan=0.0, posinf=1.0e30, neginf=-1.0e30)
    obs_fluxes = jnp.nan_to_num(obs_fluxes, nan=0.0, posinf=1.0e30, neginf=-1.0e30)
    obs_errors = jnp.nan_to_num(obs_errors, nan=1.0e30, posinf=1.0e30, neginf=1.0e30)
    agn_component = jnp.nan_to_num(agn_component, nan=0.0, posinf=1.0e30, neginf=-1.0e30)
    variability_component = jnp.nan_to_num(variability_component, nan=0.0, posinf=1.0e30, neginf=-1.0e30)
    transmitted_fraction = jnp.nan_to_num(transmitted_fraction, nan=1.0e-4, posinf=1.0, neginf=1.0e-4)
    obs_variance = obs_errors**2
    variability_nev = _agn_variability_nev(agn_bol_lum_w, agn_nev)
    var_variance = jnp.where(variability_uncertainty, variability_nev * variability_component**2, 0.0)
    # Model-uncertainty terms scale with the model flux, as in GRAHSP
    # (dualsampler.chi2_with_norm: sys_variance = (sys_error * model_fluxes)**2).
    # The AGN-template mismatch is an independent contribution.
    total_width = systematics_width
    agn_width = agn_systematics_width
    if len(filter_names):
        if len(filter_names) != pred_fluxes.shape[-1]:
            raise ValueError("filter_names must match the photometric band count")
        sdss_bands = [name in SDSS_MEAN_FILTERS for name in filter_names]
        if any(sdss_bands):
            if s_sdss is None:
                raise ValueError("s_sdss is required for SDSS mean photometry")
            # The mean-flux floor accounts for epoch scatter in these bands.
            mean = jnp.asarray(sdss_bands)
            total_width = jnp.where(mean, s_sdss, systematics_width)
            agn_width = jnp.where(mean, 0.0, agn_systematics_width)
            var_variance = jnp.where(mean, 0.0, var_variance)
    sys_variance = (total_width * pred_fluxes) ** 2 + (agn_width * agn_component) ** 2
    if nebular_line_component is not None:
        nebular_line_component = jnp.nan_to_num(nebular_line_component, nan=0.0, posinf=1.0e30, neginf=-1.0e30)
        nebular_line_sigma = jnp.expm1(
            jnp.log(10.0) * jnp.maximum(jnp.asarray(local_nebular_line_uncertainty_dex, dtype=jnp.float64), 0.0)
        )
        sys_variance = sys_variance + (nebular_line_sigma * nebular_line_component) ** 2
    if attenuation_model_uncertainty:
        tf = jnp.clip(transmitted_fraction, 1e-4, 1.0)
        neg_log = -jnp.log10(tf + 1e-4)
        log_unc_frac = jnp.minimum(-4.0 + 2.0 * neg_log, -1.0)
        att_unc = 10 ** log_unc_frac / tf
        sys_variance = sys_variance + (att_unc * pred_fluxes) ** 2
    if lyman_break_uncertainty:
        ly_unc = jnp.where(filter_wavelength / (1.0 + redshift) < 1500.0, 1.0e8, 0.0)
        sys_variance = sys_variance + (ly_unc * pred_fluxes) ** 2
    raw_total_variance = obs_variance + sys_variance + var_variance
    variance_valid = jnp.isfinite(raw_total_variance) & (raw_total_variance > 0.0)
    total_variance = jnp.nan_to_num(raw_total_variance, nan=1.0e30, posinf=1.0e30, neginf=1.0e30)
    scale = jnp.sqrt(jnp.clip(total_variance, 1e-30, 1.0e60))
    family = str(likelihood_family).lower()
    if family in {"gaussian", "normal"}:
        data_dist = dist.Normal(loc=pred_fluxes, scale=scale)
    elif family in {"student_t", "student-t", "studentt", "t"}:
        data_dist = dist.StudentT(df=student_t_df, loc=pred_fluxes, scale=scale)
    else:
        raise ValueError("likelihood.likelihood_family must be one of: 'gaussian', 'student_t'.")
    # Mask distribution inputs before evaluating them. JAX differentiates
    # both branches of ``where``; masking only the returned log probabilities
    # allows an unstable inactive tail (notably Student-t CDF gradients) to
    # poison the full gradient with NaNs.
    detection_obs = jnp.where(data_mask, obs_fluxes, pred_fluxes)
    logl_data = jnp.sum(jnp.where(data_mask, data_dist.log_prob(detection_obs), 0.0))
    # Censored measurements must use the same sampling family as detections.
    # In particular, the default Student-t likelihood has substantially
    # heavier upper-tail probability than a Gaussian at fixed scale.
    # Do not let detection-only entries enter the CDF computational graph.
    # StudentT.cdf can have a non-finite derivative in its extreme tails, and
    # masking the resulting log-CDF afterward is too late for reverse-mode AD.
    # Use a completely parameter-independent standard distribution at inactive
    # entries; active upper limits retain the configured distribution exactly.
    cdf_loc = jnp.where(upper_limits, pred_fluxes, 0.0)
    cdf_scale = jnp.where(upper_limits, scale, 1.0)
    # Evaluate inactive entries at +1 standard scale rather than exactly at
    # the location. This keeps the placeholder finite and away from the
    # Student-t CDF's problematic zero-offset derivative.
    cdf_fluxes = jnp.where(upper_limits, obs_fluxes, 1.0)
    if family in {"gaussian", "normal"}:
        limit_dist = dist.Normal(loc=cdf_loc, scale=cdf_scale)
    else:
        limit_dist = dist.StudentT(df=student_t_df, loc=cdf_loc, scale=cdf_scale)
    log_cdf = jnp.log(jnp.clip(limit_dist.cdf(cdf_fluxes), 1.0e-300, 1.0))
    logl_lim = jnp.sum(jnp.where(upper_limits, log_cdf, 0.0))
    invalid = active & ~(input_valid & auxiliary_valid & variance_valid)
    penalty = -1.0e6 * jnp.sum(invalid.astype(jnp.float64))
    loglike = logl_data + logl_lim + penalty
    if not return_diagnostics:
        return loglike

    chi2_mask = jnp.asarray(data_mask, dtype=bool) & input_valid & auxiliary_valid & variance_valid
    n_eff = jnp.sum(chi2_mask.astype(jnp.float64))
    chi2_sum = jnp.sum(
        jnp.where(
            chi2_mask,
            (obs_fluxes - pred_fluxes) ** 2 / jnp.maximum(total_variance, 1.0e-60),
            0.0,
        )
    )
    chi2 = jnp.where(n_eff > 0.0, chi2_sum, jnp.asarray(jnp.nan, dtype=jnp.float64))
    reduced_chi2 = jnp.where(
        n_eff > 0.0,
        chi2_sum / jnp.maximum(n_eff, 1.0),
        jnp.asarray(jnp.nan, dtype=jnp.float64),
    )
    return loglike, {
        "chi2": chi2,
        "n_eff": n_eff,
        "reduced_chi2": reduced_chi2,
        "sigma_total": scale,
    }


def _sample_spectral_jitter_variance(prior_config, pred_fluxes, feii_fluxes, obs_errors, mask):
    """Sample the PyQSOFit/jaxqsofit spectral jitter and return its extra variance.

    The same three terms as the spectrum-only fit, added to the quoted errors in
    quadrature: ``frac_jitter * |model|``, ``frac_fe_jitter * |Fe II|`` and
    ``add_jitter``. The quoted spectral errors are not assumed correct.

    Parameters
    ----------
    prior_config : mapping or None
        Spectral prior mapping (``context.spectral_prior_config``); None uses the
        jaxqsofit defaults.
    pred_fluxes : jax.Array
        Total model spectral fluxes in mJy, shape (n_pix,).
    feii_fluxes : jax.Array
        Fe II model spectral fluxes in mJy, shape (n_pix,).
    obs_errors : jax.Array
        1-sigma spectral uncertainties in mJy, shape (n_pix,).
    mask : jax.Array
        Boolean mask of pixels used in the likelihood, shape (n_pix,).
    """
    from ..spectral.model import _halfnormal_prior
    from ..spectral.model import _sample_prior as _sample_spectral_prior

    prior_config = {} if prior_config is None else prior_config
    prior_config = {
        "frac_fe_jitter": {"dist": "Delta", "value": 0.20},
        "add_jitter": {"dist": "Delta", "value": 0.0},
        **prior_config,
    }
    obs_errors = jnp.asarray(obs_errors, dtype=jnp.float64)
    mask = jnp.asarray(mask, dtype=bool) & jnp.isfinite(obs_errors) & (obs_errors > 0.0)
    mean_error = jnp.sum(jnp.where(mask, obs_errors, 0.0)) / jnp.maximum(jnp.sum(mask), 1)
    frac_jitter = _sample_spectral_prior(prior_config, "frac_jitter", dist.HalfNormal(0.02))
    frac_fe_jitter = _sample_spectral_prior(prior_config, "frac_fe_jitter", dist.Delta(0.20))
    add_jitter = _sample_spectral_prior(
        prior_config,
        "add_jitter",
        _halfnormal_prior(prior_config, "add_jitter", 0.1, ref_scale=mean_error),
    )
    return (
        (frac_jitter * jnp.abs(pred_fluxes)) ** 2
        + (frac_fe_jitter * jnp.abs(feii_fluxes)) ** 2
        + add_jitter**2
    )


def reference_spectroscopic_chi2(pred_fluxes, obs_fluxes, obs_errors, mask, floor):
    """Return the fixed-definition spectral chi-square diagnostics.

    The variance is ``obs_errors**2 + (floor * |pred_fluxes|)**2`` on every
    valid pixel, with no fitted noise term and no likelihood weight; ``n`` is
    the number of valid pixels. This matches the spectral chi-square of
    jaxsedfit versions that used a fixed fractional systematic floor, so a
    cut on it keeps the same meaning whatever spectral noise model is fitted.

    Returns
    -------
    dict
        ``chi2`` (sum), ``n_eff`` (number of valid pixels) and
        ``reduced_chi2`` (NaN when no pixel is valid).
    """
    pred_fluxes = jnp.asarray(pred_fluxes, dtype=jnp.float64)
    obs_fluxes = jnp.asarray(obs_fluxes, dtype=jnp.float64)
    obs_errors = jnp.asarray(obs_errors, dtype=jnp.float64)
    valid = (
        jnp.asarray(mask, dtype=bool)
        & jnp.isfinite(pred_fluxes)
        & jnp.isfinite(obs_fluxes)
        & jnp.isfinite(obs_errors)
        & (obs_errors > 0.0)
    )
    pred = jnp.where(valid, pred_fluxes, 0.0)
    obs = jnp.where(valid, obs_fluxes, 0.0)
    err = jnp.where(valid, obs_errors, 1.0)
    variance = err**2 + (jnp.maximum(jnp.asarray(floor, dtype=jnp.float64), 0.0) * pred) ** 2
    n_eff = jnp.sum(valid.astype(jnp.float64))
    chi2_sum = jnp.sum(jnp.where(valid, (obs - pred) ** 2 / jnp.maximum(variance, 1.0e-60), 0.0))
    nan = jnp.asarray(jnp.nan, dtype=jnp.float64)
    return {
        "chi2": jnp.where(n_eff > 0.0, chi2_sum, nan),
        "n_eff": n_eff,
        "reduced_chi2": jnp.where(n_eff > 0.0, chi2_sum / jnp.maximum(n_eff, 1.0), nan),
    }


def spectroscopic_loglike(
    pred_fluxes,
    obs_fluxes,
    obs_errors,
    mask,
    jitter_variance,
    student_t_df,
    return_diagnostics=False,
):
    """Evaluate the observed-frame spectral log-likelihood.

    Parameters
    ----------
    pred_fluxes : jax.Array
        Model spectral fluxes in mJy, shape (n_pix,).
    obs_fluxes : jax.Array
        Observed spectral fluxes in mJy, shape (n_pix,).
    obs_errors : jax.Array
        1-sigma spectral uncertainties in mJy, shape (n_pix,).
    mask : jax.Array
        Boolean mask of pixels used in the likelihood, shape (n_pix,).
    jitter_variance : float or jax.Array
        Extra variance added to ``obs_errors**2`` in mJy^2, scalar or shape
        (n_pix,); see :func:`_sample_spectral_jitter_variance`.
    student_t_df : float or jax.Array
        Student-t degrees of freedom.
    return_diagnostics : bool, optional
        If True, also return standardized-residual chi-square diagnostics
        using the same effective variance as the spectral likelihood.
    """
    pred_fluxes = jnp.asarray(pred_fluxes, dtype=jnp.float64)
    obs_fluxes = jnp.asarray(obs_fluxes, dtype=jnp.float64)
    obs_errors = jnp.asarray(obs_errors, dtype=jnp.float64)
    mask = jnp.asarray(mask, dtype=bool)
    input_valid = (
        jnp.isfinite(pred_fluxes)
        & jnp.isfinite(obs_fluxes)
        & jnp.isfinite(obs_errors)
        & (obs_errors > 0.0)
    )
    pred_fluxes = jnp.nan_to_num(pred_fluxes, nan=0.0, posinf=1.0e30, neginf=-1.0e30)
    obs_fluxes = jnp.nan_to_num(obs_fluxes, nan=0.0, posinf=1.0e30, neginf=-1.0e30)
    obs_errors = jnp.nan_to_num(obs_errors, nan=1.0e30, posinf=1.0e30, neginf=1.0e30)
    variance = obs_errors**2 + jnp.maximum(jnp.asarray(jitter_variance, dtype=jnp.float64), 0.0)
    variance_valid = jnp.isfinite(variance) & (variance > 0.0)
    scale = jnp.sqrt(jnp.clip(variance, 1e-30, 1.0e60))
    student = dist.StudentT(df=student_t_df, loc=pred_fluxes, scale=scale)
    valid = mask & input_valid & variance_valid & jnp.isfinite(scale)
    penalty = -1.0e6 * jnp.sum((mask & ~valid).astype(jnp.float64))
    loglike = jnp.sum(jnp.where(valid, student.log_prob(obs_fluxes), 0.0)) + penalty
    if not return_diagnostics:
        return loglike

    n_eff = jnp.sum(valid.astype(jnp.float64))
    chi2_sum = jnp.sum(
        jnp.where(
            valid,
            (obs_fluxes - pred_fluxes) ** 2 / jnp.maximum(variance, 1.0e-60),
            0.0,
        )
    )
    chi2 = jnp.where(n_eff > 0.0, chi2_sum, jnp.asarray(jnp.nan, dtype=jnp.float64))
    reduced_chi2 = jnp.where(
        n_eff > 0.0,
        chi2_sum / jnp.maximum(n_eff, 1.0),
        jnp.asarray(jnp.nan, dtype=jnp.float64),
    )
    return loglike, {
        "chi2": chi2,
        "n_eff": n_eff,
        "reduced_chi2": reduced_chi2,
    }
