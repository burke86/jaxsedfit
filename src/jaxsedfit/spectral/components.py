"""Spectral features for joint SED and spectrum fits.

Samples and evaluates the AGN emission lines, Fe II and Balmer continuum on the
observed spectral pixels, around the continuum from the SED model, including the
instrumental broadening and custom components. Use the public interface in
:mod:`jaxsedfit.spectral.api`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist

from dataclasses import replace

from .balmer import (
    BALMER_SERIES_SCALE_PRIOR_SIGMA,
    balmer_series_plan,
    continuum_tied_series_anchor,
    hbeta_profile_from_components,
    render_balmer_series,
)
from .defaults import _build_default_prior_config
from .model import (
    BALMER_VEL_KMS_DEFAULT,
    BALMER_VEL_KMS_MAX,
    C_KMS,
    _balmer_continuum_jax,
    _broad_line_mask,
    _line_meta_array,
    _line_meta_broad_mask,
    _fe_template_component,
    _np_to_jnp,
    _positive_multiplicative_calibration,
    _sample_tied_line_groups,
    feii_basis_weights,
    feii_optical_scale,
    mix_feii_basis,
    _split_many_gauss_lnlam,
    build_tied_line_meta_from_linelist,
    tied_line_coverage_mask,
)
from .reparameterization import NORMAL_LOGNORMAL_STANDARDIZATION, TruncatedLogNormal, standardized_prior_site
from .custom_components import (
    CustomComponentSpec,
    CustomLineComponentSpec,
    bal_component_transmission,
    custom_component_param_site,
    is_bal_absorption_component,
    normalize_custom_components,
    normalize_custom_line_components,
    split_spectral_components,
)
from .contract import normalize_line_definitions


def _sample_standardizable_feature_prior(site_name: str, prior):
    """Sample a physical feature prior and advertise an exact NUTS axis."""
    return numpyro.sample(
        site_name,
        prior,
        infer={
            NORMAL_LOGNORMAL_STANDARDIZATION: {
                "auxiliary_name": standardized_prior_site(site_name),
            }
        },
    )


@dataclass(frozen=True)
class SpectralComponentConfig:
    """Reusable shared spectral-component settings for external joint models.

    ``evaluate_joint_spectral_components`` operates in f_nu units because the
    external SED continuum is passed as ``continuum_mjy``. Internally generated
    Fe II and Balmer-continuum templates are native f_lambda shapes; before they
    are added to the mJy continuum, their shapes are converted to f_nu by
    multiplying by ``(lambda / pivot)^2``. The sampled Fe/Balmer normalizations
    therefore remain mJy-like amplitudes at the configured pivot. The optical
    Fe II piece (redward of 3600 Angstrom) is additionally scaled by
    ``exp(feii_log_op_over_uv)``, so with an optical pivot the Fe II amplitude
    at the pivot is ``feii_norm * exp(feii_log_op_over_uv)``. With the Balmer
    continuum, the broad high-order Balmer series (H-epsilon and up, see
    :mod:`jaxsedfit.balmer`) is added to the Balmer component, tied to
    the fitted broad H-beta profile with one scale factor
    (``balmer_series_scale``); without broad H-beta the series is tied to the
    continuum at the edge instead. With a K-component Fe II basis
    (``feii_template_flux`` of shape (K, n)), the optical-to-UV ratio is
    replaced by K - 1 basis logits (``feii_basis_logit``, Normal(0, 1)); the
    basis weights are ``softmax(log(feii_basis_mean_weights) + [logits, 0])``
    and the mixed basis is broadened and shifted like a single template. These
    Normal/LogNormal sample sites advertise
    optional exact standard-Normal NUTS coordinates. Runners that do not
    enable that reparameterization keep the original physical sites and
    standalone behavior unchanged.
    """

    use_lines: bool = True
    use_feii: bool = False
    use_balmer_continuum: bool = False
    multiplicative_tilt: bool = False
    tied_lines: bool = True
    line_table: Sequence[Any] | None = None
    line_prior_config: Mapping[str, Any] | None = None
    line_flux_scale_mjy: float = 1.0
    include_elg_narrow_lines: bool = False
    include_high_ionization_lines: bool = False
    line_coverage_rest: tuple[float, float] | None = None
    # Rest-frame (min, max) coverage of the data, possibly traced; when set, tied
    # lines outside it get zero amplitude (the table itself comes from line_coverage_rest).
    line_mask_coverage_rest: Any | None = None
    # (init, min, max) amplitude per tied flux group, possibly traced, replacing the
    # table's values (fixed tables shared by a batch; see AGNConfig.line_activation_rest).
    line_amp_groups: Any | None = None
    line_centers_rest: Sequence[float] | None = None
    line_names: Sequence[str] | None = None
    broad_line_names: Sequence[str] = ()
    line_amp_prior_sigma: float = 2.0
    broad_fwhm_kms_default: float = 3000.0
    narrow_fwhm_kms_default: float = 500.0
    fixed_narrow_fwhm_kms: Any | None = None
    fixed_narrow_amp_scale: Any | None = None
    line_velocity_sigma_kms: float = 500.0
    feii_fwhm_kms_default: float = 3000.0
    # Upper limit of the Fe II width prior; without it a smooth, very broad Fe II
    # template can stand in for continuum misfit.
    feii_fwhm_kms_max: float = 10000.0
    # Fe II velocity shift limit (v/c); about 3000 km/s, as in PyQSOFit.
    feii_shift_max: float = 0.01
    # Balmer-continuum width prior, as a Gaussian velocity sigma (not a FWHM).
    # The default is the sigma of a 3000 km/s FWHM line. The upper limit is the
    # sigma of the Fe II FWHM limit, so a very broad Balmer continuum cannot
    # erase the 3646 Angstrom edge and stand in for continuum misfit.
    balmer_velocity_kms_default: float = BALMER_VEL_KMS_DEFAULT
    balmer_velocity_kms_max: float = BALMER_VEL_KMS_MAX
    broadening_convolution: str = "fft"
    feii_fnu_pivot_rest: float | None = None
    # Reference weights of a K-component Fe II basis, shape (K,); None gives
    # equal weights. Unused for a single Fe II template.
    feii_basis_mean_weights: Sequence[float] | None = None
    balmer_fnu_pivot_rest: float | None = 3000.0
    custom_components: Sequence[CustomComponentSpec] = ()
    custom_line_components: Sequence[CustomLineComponentSpec] = ()
    components: Sequence[Any] = ()

    def __post_init__(self) -> None:
        method = str(self.broadening_convolution).lower()
        if method not in {"fft", "direct"}:
            raise ValueError("SpectralComponentConfig.broadening_convolution must be 'fft' or 'direct'.")
        object.__setattr__(self, "broadening_convolution", method)
        if self.feii_basis_mean_weights is not None:
            object.__setattr__(
                self,
                "feii_basis_mean_weights",
                tuple(float(value) for value in np.asarray(self.feii_basis_mean_weights, dtype=float).reshape(-1)),
            )
        unified_continuum, unified_lines = split_spectral_components(self.components)
        object.__setattr__(
            self,
            "custom_components",
            normalize_custom_components((*self.custom_components, *unified_continuum)),
        )
        object.__setattr__(
            self,
            "custom_line_components",
            normalize_custom_line_components((*self.custom_line_components, *unified_lines)),
        )
        continuum_names = {component.name for component in self.custom_components}
        duplicate_names = continuum_names.intersection(
            component.name for component in self.custom_line_components
        )
        if duplicate_names:
            raise ValueError(
                f"Custom continuum and line component names must be unique: {sorted(duplicate_names)}"
            )


def _is_feii_basis(feii_template_flux) -> bool:
    """Whether the Fe II template argument is a K-component basis, shape (K, n)."""
    return feii_template_flux is not None and np.ndim(feii_template_flux) == 2


def _feii_basis_mean_weights(cfg, n_basis: int):
    """Reference weights of an Fe II basis with ``n_basis`` spectra (equal if unset)."""
    if cfg.feii_basis_mean_weights is None:
        return jnp.full((n_basis,), 1.0 / n_basis, dtype=jnp.float64)
    weights = jnp.asarray(cfg.feii_basis_mean_weights, dtype=jnp.float64)
    if weights.shape != (n_basis,):
        raise ValueError(
            f"SpectralComponentConfig.feii_basis_mean_weights has {weights.size} values "
            f"but the Fe II basis has {n_basis} spectra."
        )
    return weights


def _custom_wave(wave_obs, wave_rest, component):
    return wave_rest if component.frame == "rest" else wave_obs


def _render_custom_components(wave_obs, wave_rest, state, cfg):
    models = {}
    for component in (*cfg.custom_components, *cfg.custom_line_components):
        params = state.get(f"custom:{component.prefix}", {})
        models[component.output_name] = jnp.asarray(
            component.evaluate(_custom_wave(wave_obs, wave_rest, component), params, component.metadata),
            dtype=jnp.float64,
        )
    return models


def _apply_bal_absorption(
    wave,
    raw_custom,
    state,
    cfg,
    *,
    line_broad,
    line_narrow,
    feii,
    balmer,
    bal_continuum_mjy=None,
):
    """Apply partial-covering BAL transmission to compact AGN components.

    BAL component evaluators return optical depth, not flux.  This helper is
    the single conversion point from those positive optical-depth profiles to
    multiplicative transmission and negative diagnostic flux decrements.
    Host, torus, and narrow-line light are intentionally absent from the BAL
    reference and therefore remain unattenuated.
    """
    zero = jnp.zeros_like(wave)
    one = jnp.ones_like(wave)
    bal_components = tuple(
        component
        for component in cfg.custom_components
        if is_bal_absorption_component(component)
    )
    additive_components = tuple(
        component
        for component in cfg.custom_components
        if not is_bal_absorption_component(component)
    )

    additive_continuum = sum(
        (raw_custom[component.output_name] for component in additive_components),
        zero,
    )
    custom_line_broad = sum(
        (
            raw_custom[component.output_name]
            for component in cfg.custom_line_components
            if component.line_kind == "broad"
        ),
        zero,
    )
    custom_line_narrow = sum(
        (
            raw_custom[component.output_name]
            for component in cfg.custom_line_components
            if component.line_kind == "narrow"
        ),
        zero,
    )
    line_broad_unattenuated = line_broad + custom_line_broad
    line_narrow_unattenuated = line_narrow + custom_line_narrow

    transmission = one
    component_transmissions = {}
    for component in bal_components:
        params = state.get(f"custom:{component.prefix}", {})
        component_transmission = bal_component_transmission(
            raw_custom[component.output_name],
            params,
        )
        component_transmissions[component.output_name] = component_transmission
        transmission = transmission * component_transmission
    transmission = jnp.clip(transmission, 1.0e-6, 1.0)

    bal_continuum = (
        zero
        if bal_continuum_mjy is None
        else jnp.asarray(bal_continuum_mjy, dtype=jnp.float64)
    )
    bal_reference = (
        bal_continuum
        + additive_continuum
        + line_broad_unattenuated
        + feii
        + balmer
    )
    bal_decrement = bal_reference * (transmission - 1.0)

    custom_models = {}
    for component in additive_components:
        custom_models[component.output_name] = (
            raw_custom[component.output_name] * transmission
        )
    for component in cfg.custom_line_components:
        component_model = raw_custom[component.output_name]
        if component.line_kind == "broad":
            component_model = component_model * transmission
        custom_models[component.output_name] = component_model
    running_transmission = one
    for component in bal_components:
        component_transmission = component_transmissions[component.output_name]
        # Attribute only the additional decrement introduced at this stage.
        # These transition diagnostics therefore sum exactly to the combined
        # product decrement, even where BAL troughs overlap.
        custom_models[component.output_name] = (
            bal_reference
            * running_transmission
            * (component_transmission - 1.0)
        )
        running_transmission = running_transmission * component_transmission

    return {
        "line_broad": line_broad_unattenuated * transmission,
        "line_narrow": line_narrow_unattenuated,
        "feii": feii * transmission,
        "balmer": balmer * transmission,
        "custom_continuum": (
            additive_continuum * transmission
            + bal_continuum * (transmission - 1.0)
        ),
        "custom": custom_models,
        "bal_transmission": transmission,
        "bal_decrement": bal_decrement,
        "bal_component_transmissions": component_transmissions,
    }


def _as_config(config: SpectralComponentConfig | None) -> SpectralComponentConfig:
    """Return an explicit spectral-component config, filling defaults when absent.


    Parameters
    ----------
    config : SpectralComponentConfig or None
        Component configuration; anything else is replaced by a default
        ``SpectralComponentConfig()``.
    """
    return config if isinstance(config, SpectralComponentConfig) else SpectralComponentConfig()


def _component_prior_config(cfg: SpectralComponentConfig) -> dict[str, Any]:
    """Return the prior configuration for external component fits.

    Parameters
    ----------
    cfg : SpectralComponentConfig
        Configuration providing ``line_prior_config``, ``line_table`` and default-line
        options.
    """
    if cfg.line_prior_config is None:
        prior = _build_default_prior_config(
            np.asarray([max(float(cfg.line_flux_scale_mjy), 1.0e-8)], dtype=float),
            include_elg_narrow_lines=bool(cfg.include_elg_narrow_lines),
            include_high_ionization_lines=bool(cfg.include_high_ionization_lines),
        )
        if hasattr(prior, "to_mapping"):
            prior = prior.to_mapping()
    else:
        prior = cfg.line_prior_config
        if hasattr(prior, "to_mapping"):
            prior = prior.to_mapping()
        prior = copy.deepcopy(dict(prior))
    if cfg.line_table is not None:
        prior.setdefault("line", {})
        prior["line"]["table"] = normalize_line_definitions(cfg.line_table)
    return prior


def _line_table_from_prior_config(prior_config: Mapping[str, Any]):
    """Extract a line table from the canonical ``line.table`` layout.

    Parameters
    ----------
    prior_config : Mapping[str, Any]
        Prior configuration mapping, possibly containing ``["line"]["table"]``.
    """
    line_cfg = prior_config.get("line", None)
    if isinstance(line_cfg, Mapping):
        if "table" in line_cfg:
            return line_cfg["table"]
    return None


def build_joint_tied_line_meta(config: SpectralComponentConfig | None = None):
    """Build joint metadata using the standard line-coverage activation."""
    cfg = _as_config(config)
    if not cfg.use_lines or not cfg.tied_lines or cfg.line_centers_rest is not None:
        return None
    prior_config = _component_prior_config(cfg)
    line_table = _line_table_from_prior_config(prior_config)
    if line_table is None:
        return None
    if cfg.line_coverage_rest is None:
        activation_wave = np.asarray([1.0, 1.0e8], dtype=float)
    else:
        lo, hi = sorted(map(float, cfg.line_coverage_rest))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            return None
        activation_wave = np.asarray([lo, hi], dtype=float)
    tied_line_meta = build_tied_line_meta_from_linelist(
        line_table,
        activation_wave,
    )
    return tied_line_meta if int(tied_line_meta["n_lines"]) > 0 else None


def _instrumental_sigma_pixels(instrumental_sigma_ln, wave_obs):
    """Return per-pixel instrumental sigma in ln(wavelength), or None when absent.

    Parameters
    ----------
    instrumental_sigma_ln : float or jax.Array
        Scalar or per-pixel Gaussian instrumental sigma in ln(wavelength); must be
        static (known before sampling), e.g. derived from the spectrum's resolving power.
    wave_obs : jax.Array
        Observed-frame wavelength grid the sigma applies to.
    """
    if instrumental_sigma_ln is None:
        return None
    if isinstance(instrumental_sigma_ln, jax.core.Tracer):
        # Per-object resolution in a batched fit: the caller decided it is present.
        sigma = jnp.broadcast_to(jnp.asarray(instrumental_sigma_ln, dtype=jnp.float64), jnp.shape(wave_obs))
        return jnp.where(jnp.isfinite(sigma) & (sigma > 0.0), sigma, 0.0)
    sigma = np.broadcast_to(np.asarray(instrumental_sigma_ln, dtype=float), np.shape(wave_obs))
    sigma = np.where(np.isfinite(sigma) & (sigma > 0.0), sigma, 0.0)
    return sigma if np.any(sigma > 0.0) else None


def _split_instrument_broadened_gauss_lnlam(lnwave, amps, mus, sigs, broad_mask, sigma_inst_ln):
    """Evaluate ln-wavelength Gaussians convolved with a per-pixel instrumental Gaussian.

    Amplitudes are rescaled so each line's integrated flux is unchanged; ``amps`` and
    ``sigs`` stay the intrinsic values.

    Parameters
    ----------
    lnwave : jax.Array
        ln(rest wavelength) of each pixel.
    amps, mus, sigs : jax.Array
        Intrinsic per-component amplitudes, ln-centers, and ln-sigmas.
    broad_mask : jax.Array
        1 for broad components, 0 for narrow.
    sigma_inst_ln : jax.Array
        Per-pixel instrumental sigma in ln(wavelength).
    """
    sigma_inst = jnp.asarray(sigma_inst_ln, dtype=jnp.float64)[:, None]
    effective_sigs = jnp.sqrt(jnp.square(sigs[None, :]) + jnp.square(sigma_inst))
    effective_amps = (
        amps[None, :]
        * sigs[None, :]
        / jnp.maximum(effective_sigs, 1.0e-30)
        * jnp.exp(0.5 * (jnp.square(sigs[None, :]) - jnp.square(effective_sigs)))
    )
    profiles = effective_amps * jnp.exp(-0.5 * jnp.square((lnwave[:, None] - mus[None, :]) / effective_sigs))
    total = jnp.sum(profiles, axis=1)
    broad = jnp.sum(profiles * broad_mask[None, :], axis=1)
    return total, broad, total - broad


def _add_in_quadrature(width, instrumental_width):
    """Combine an intrinsic and an instrumental width; exact when a static latter is zero."""
    if not isinstance(instrumental_width, jax.core.Tracer) and instrumental_width == 0.0:
        return width
    return jnp.sqrt(jnp.square(width) + instrumental_width**2)


def _broaden_per_instrument(evaluate, sigma_inst_ln, like, instrument_index=None):
    """Evaluate a broadened template once per distinct instrumental sigma and merge.

    Parameters
    ----------
    evaluate : callable
        ``evaluate(sigma_inst_ln)`` returning the component on every pixel for one
        scalar instrumental sigma in ln(wavelength).
    sigma_inst_ln : jax.Array or None
        Static per-pixel instrumental sigma, or None.
    like : jax.Array
        Array whose shape the result takes.
    instrument_index : array_like of int, optional
        Static spectrum index of each pixel. Required when ``sigma_inst_ln`` is
        traced (per-object resolution in a batched fit): the template is then
        evaluated once per spectrum instead of once per distinct value.
    """
    if sigma_inst_ln is None:
        return evaluate(0.0)
    model = jnp.zeros_like(like)
    if isinstance(sigma_inst_ln, jax.core.Tracer):
        if instrument_index is None:
            raise ValueError("A traced instrumental sigma needs the per-pixel instrument_index.")
        index = np.asarray(instrument_index)
        for value in np.unique(index):
            pixels = index == value
            model = jnp.where(jnp.asarray(pixels), evaluate(sigma_inst_ln[int(np.flatnonzero(pixels)[0])]), model)
        return model
    for value in np.unique(sigma_inst_ln):
        model = jnp.where(jnp.asarray(sigma_inst_ln == value), evaluate(float(value)), model)
    return model


# Static per-component metadata carried in the line state for the photometric
# projection; not emitted as trace sites (it never changes between draws).
_STATIC_LINE_STATE_KEYS = frozenset({"line_ln_lambda0_per_component"})


def _evaluate_tied_line_components(
    wave_rest,
    cfg: SpectralComponentConfig,
    *,
    site_prefix: str,
    feature_amplitude_scale=1.0,
    instrumental_sigma_ln=None,
):
    """Evaluate the grouped tied-line model on a rest-frame grid.

    Parameters
    ----------
    wave_rest : jax.Array
        Rest-frame wavelength grid in Angstrom; Gaussians are evaluated in ln(lambda).
    cfg : SpectralComponentConfig
        Component configuration controlling the line table and narrow-line overrides.
    site_prefix : str
        Prefix for the NumPyro sample-site names.
    feature_amplitude_scale : float or jax.Array
        Calibration scale of the observed spectrum; sampled amplitudes are divided by it
        (see :func:`evaluate_joint_spectral_components`).
    instrumental_sigma_ln : float or jax.Array, optional
        Instrumental Gaussian sigma in ln(wavelength), scalar or per pixel; None leaves
        the lines unconvolved.
    """
    prior_config = _component_prior_config(cfg)
    tied_line_meta = build_joint_tied_line_meta(cfg)
    if tied_line_meta is None:
        return jnp.zeros_like(wave_rest), jnp.zeros_like(wave_rest), jnp.zeros_like(wave_rest), {}
    if cfg.line_amp_groups is not None:
        amp_groups = jnp.asarray(cfg.line_amp_groups, dtype=jnp.float64)
        tied_line_meta = dict(tied_line_meta)
        for row, key in enumerate(("amp_init_group", "amp_min_group", "amp_max_group")):
            tied_line_meta[key] = tied_line_meta[f"{key}_jax"] = amp_groups[row]

    dmu_group, sig_group, amp_group = _sample_tied_line_groups(
        tied_line_meta,
        prior_config,
        site_prefix=site_prefix,
    )

    dmu = dmu_group[
        _line_meta_array(tied_line_meta, "vgroup", jax_key="vgroup_jax", dtype=jnp.int32)
    ]
    sigs = sig_group[
        _line_meta_array(tied_line_meta, "wgroup", jax_key="wgroup_jax", dtype=jnp.int32)
    ]
    amps = amp_group[
        _line_meta_array(tied_line_meta, "fgroup", jax_key="fgroup_jax", dtype=jnp.int32)
    ] * _line_meta_array(tied_line_meta, "flux_ratio", jax_key="flux_ratio_jax")
    amps = amps / jnp.maximum(
        jnp.asarray(feature_amplitude_scale, dtype=jnp.float64),
        1.0e-12,
    )
    if cfg.line_mask_coverage_rest is not None:
        amps = amps * tied_line_coverage_mask(tied_line_meta, cfg.line_mask_coverage_rest)
    mus = _line_meta_array(tied_line_meta, "ln_lambda0") + dmu

    broad_mask = jnp.asarray(_line_meta_broad_mask(tied_line_meta), dtype=jnp.float64)
    if cfg.fixed_narrow_fwhm_kms is not None:
        fixed_narrow_sig = jnp.maximum(
            jnp.asarray(cfg.fixed_narrow_fwhm_kms, dtype=jnp.float64),
            1.0,
        ) / (299792.458 * 2.354820045)
        sigs = jnp.where(broad_mask > 0.0, sigs, fixed_narrow_sig)
    narrow_amp_scale = (
        jnp.maximum(jnp.asarray(cfg.fixed_narrow_amp_scale, dtype=jnp.float64), 1.0e-12)
        if cfg.fixed_narrow_amp_scale is not None
        else jnp.asarray(1.0, dtype=jnp.float64)
    )
    amps = amps * (broad_mask + (1.0 - broad_mask) * narrow_amp_scale)
    narrow_weights = jnp.clip(amps * (1.0 - broad_mask), 0.0, None)
    narrow_weight_sum = jnp.sum(narrow_weights)
    narrow_fwhm_kms = jnp.where(
        narrow_weight_sum > 0.0,
        299792.458 * 2.354820045 * jnp.sum(sigs * narrow_weights) / jnp.maximum(narrow_weight_sum, 1.0e-30),
        jnp.asarray(float(cfg.narrow_fwhm_kms_default), dtype=jnp.float64),
    )
    lnwave = jnp.log(wave_rest)
    if instrumental_sigma_ln is None:
        total, broad, narrow, _ = _split_many_gauss_lnlam(
            lnwave,
            amps,
            mus,
            sigs,
            broad_mask,
        )
    else:
        total, broad, narrow = _split_instrument_broadened_gauss_lnlam(
            lnwave, amps, mus, sigs, broad_mask, instrumental_sigma_ln
        )
    diagnostics = {
        "line_amp_per_component": amps,
        "line_mu_per_component": mus,
        "line_ln_lambda0_per_component": _line_meta_array(tied_line_meta, "ln_lambda0"),
        "line_sig_per_component": sigs,
        "line_broad_mask_per_component": broad_mask,
        "line_narrow_fwhm_kms": narrow_fwhm_kms,
        "line_narrow_amp_scale": narrow_amp_scale,
    }
    return total, broad, narrow, diagnostics


def _evaluate_simple_line_components(
    wave_rest,
    continuum_model,
    cfg: SpectralComponentConfig,
    *,
    site_prefix: str,
    feature_amplitude_scale=1.0,
    instrumental_sigma_ln=None,
):
    """Backward-compatible explicit Gaussian line list.

    Parameters
    ----------
    wave_rest : jax.Array
        Rest-frame wavelength grid in Angstrom.
    continuum_model : jax.Array
        Continuum model (mJy) on ``wave_rest``; its median sets the line-amplitude prior
        scale.
    cfg : SpectralComponentConfig
        Configuration with ``line_centers_rest`` (Angstrom), ``line_names`` and
        width/velocity defaults.
    site_prefix : str
        Prefix for the NumPyro sample-site names.
    feature_amplitude_scale : float or jax.Array
        Calibration scale of the observed spectrum; sampled amplitudes are divided by it
        (see :func:`evaluate_joint_spectral_components`).
    instrumental_sigma_ln : float or jax.Array, optional
        Instrumental Gaussian sigma in ln(wavelength), scalar or per pixel; None leaves
        the lines unconvolved.
    """
    line_model = jnp.zeros_like(wave_rest)
    broad_model = jnp.zeros_like(wave_rest)
    narrow_model = jnp.zeros_like(wave_rest)
    if not cfg.line_centers_rest:
        return line_model, broad_model, narrow_model, {}
    line_names = cfg.line_names or tuple(f"line_{i}" for i, _ in enumerate(cfg.line_centers_rest))
    broad_names = {str(name) for name in cfg.broad_line_names}
    amplitude_scale = jnp.maximum(
        jnp.asarray(feature_amplitude_scale, dtype=jnp.float64),
        1.0e-12,
    )
    cont_scale = jnp.maximum(jnp.nanmedian(jnp.abs(continuum_model)) * amplitude_scale, 1.0e-8)
    amps, mus, sigs, broad_flags = [], [], [], []
    nominal_ln = []
    for name, center in zip(line_names, cfg.line_centers_rest):
        is_broad = str(name) in broad_names
        default_fwhm = cfg.broad_fwhm_kms_default if is_broad else cfg.narrow_fwhm_kms_default
        amp = numpyro.sample(
            f"{site_prefix}_line_amp_{name}",
            dist.LogNormal(jnp.log(cont_scale * 0.1), cfg.line_amp_prior_sigma),
        )
        amp = amp / amplitude_scale
        fwhm = numpyro.sample(
            f"{site_prefix}_line_fwhm_{name}",
            dist.LogNormal(jnp.log(max(default_fwhm, 1.0)), 0.5),
        )
        if (not is_broad) and cfg.fixed_narrow_fwhm_kms is not None:
            fwhm = jnp.maximum(jnp.asarray(cfg.fixed_narrow_fwhm_kms, dtype=jnp.float64), 1.0)
        if (not is_broad) and cfg.fixed_narrow_amp_scale is not None:
            amp = amp * jnp.maximum(jnp.asarray(cfg.fixed_narrow_amp_scale, dtype=jnp.float64), 1.0e-12)
        velocity = numpyro.sample(
            f"{site_prefix}_line_velocity_{name}",
            dist.Normal(0.0, max(cfg.line_velocity_sigma_kms, 1.0)),
        )
        center_shifted = jnp.asarray(float(center), dtype=jnp.float64) * (1.0 + velocity / 299792.458)
        sigma = jnp.maximum(center_shifted * fwhm / 299792.458 / 2.354820045, 1.0e-6)
        if instrumental_sigma_ln is None:
            component = amp * jnp.exp(-0.5 * jnp.square((wave_rest - center_shifted) / sigma))
        else:
            # Convolve with the instrument; amp * sigma (the line flux) is conserved.
            sigma_eff = jnp.sqrt(
                jnp.square(sigma) + jnp.square(center_shifted * jnp.asarray(instrumental_sigma_ln))
            )
            component = amp * sigma / sigma_eff * jnp.exp(
                -0.5 * jnp.square((wave_rest - center_shifted) / sigma_eff)
            )
        line_model = line_model + component
        broad_model = broad_model + jnp.where(is_broad, component, 0.0)
        narrow_model = narrow_model + jnp.where(is_broad, 0.0, component)
        # ln-lambda equivalent of this Gaussian, so photometric line projection sees it.
        amps.append(amp)
        mus.append(jnp.log(center_shifted))
        nominal_ln.append(float(np.log(float(center))))
        sigs.append(jnp.maximum(fwhm / 299792.458 / 2.354820045, 1.0e-12))
        broad_flags.append(1.0 if is_broad else 0.0)
    return line_model, broad_model, narrow_model, {
        "line_amp_per_component": jnp.stack(amps),
        "line_mu_per_component": jnp.stack(mus),
        "line_ln_lambda0_per_component": jnp.asarray(nominal_ln, dtype=jnp.float64),
        "line_sig_per_component": jnp.stack(sigs),
        "line_broad_mask_per_component": jnp.asarray(broad_flags, dtype=jnp.float64),
        "line_narrow_fwhm_kms": (
            jnp.maximum(jnp.asarray(cfg.fixed_narrow_fwhm_kms, dtype=jnp.float64), 1.0)
            if cfg.fixed_narrow_fwhm_kms is not None
            else jnp.asarray(float(cfg.narrow_fwhm_kms_default), dtype=jnp.float64)
        ),
        "line_narrow_amp_scale": (
            jnp.maximum(jnp.asarray(cfg.fixed_narrow_amp_scale, dtype=jnp.float64), 1.0e-12)
            if cfg.fixed_narrow_amp_scale is not None
            else jnp.asarray(1.0, dtype=jnp.float64)
        ),
    }


def _flambda_shape_to_fnu_mjy_shape(wave_rest, flambda_shape, pivot_rest):
    """Convert a relative f_lambda component shape to an f_nu shape.

    The conversion is normalized at ``pivot_rest`` so component amplitudes stay
    in the same mJy-like scale. This preserves the external API while avoiding
    adding f_lambda-shaped Fe/Balmer templates directly to an f_nu continuum.

    Parameters
    ----------
    wave_rest : jax.Array
        Rest-frame wavelength grid in Angstrom.
    flambda_shape : jax.Array
        Relative f_lambda-shaped component on ``wave_rest``.
    pivot_rest : float or None
        Rest wavelength (Angstrom) where the conversion is unity; None uses the median
        of ``wave_rest``.
    """
    wave_rest = jnp.asarray(wave_rest, dtype=jnp.float64)
    flambda_shape = jnp.asarray(flambda_shape, dtype=jnp.float64)
    if pivot_rest is None:
        pivot = jnp.nanmedian(wave_rest)
    else:
        pivot = jnp.asarray(float(pivot_rest), dtype=jnp.float64)
    pivot = jnp.maximum(pivot, 1.0e-8)
    return flambda_shape * jnp.square(jnp.clip(wave_rest, 1.0e-8, None) / pivot)


def _balmer_series_plan(cfg: SpectralComponentConfig):
    """Static plan of the high-order Balmer series for this configuration.

    Returns the indices of the broad H-beta components among the fitted line
    components (None without broad H-beta) and the first series level, one
    above the highest broad Balmer line of the full line table (at least 6,
    see :func:`jaxsedfit.balmer.balmer_series_first_level`). The plan does not
    depend on ``use_lines``, so a smooth-feature rendering without lines uses
    the same first level.
    """
    if cfg.line_centers_rest is not None:
        waves = np.asarray(cfg.line_centers_rest, dtype=float)
        names = cfg.line_names or tuple(f"line_{i}" for i, _ in enumerate(waves))
        broad_names = {str(name) for name in cfg.broad_line_names}
        broad = np.asarray([str(name) in broad_names for name in names], dtype=float)
        return balmer_series_plan(waves, broad, waves, broad)
    if not cfg.tied_lines:
        return balmer_series_plan(np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0))
    line_cfg = replace(cfg, use_lines=True)
    meta = build_joint_tied_line_meta(line_cfg)
    if meta is None:
        component_waves, component_broad = np.zeros(0), np.zeros(0)
    else:
        component_waves = np.asarray(meta["line_lambda"], dtype=float)
        component_broad = _line_meta_broad_mask(meta)
    table = _line_table_from_prior_config(_component_prior_config(line_cfg)) or []
    rows = list(normalize_line_definitions(table))
    table_waves = np.asarray([float(row["lambda"]) for row in rows], dtype=float)
    table_broad = _broad_line_mask([row.get("linename", "") for row in rows])
    return balmer_series_plan(component_waves, component_broad, table_waves, table_broad)


def _render_balmer_series_state(wave_rest, state, cfg: SpectralComponentConfig, extra_sigma_ln=0.0):
    """Render the high-order Balmer series (f_nu, mJy) from a sampled feature state.

    With broad H-beta in the state (``balmer_series_hbeta_*``, non-zero) the
    series follows the H-beta profile and flux. Otherwise it is tied to the
    Balmer continuum at the edge with the continuum velocity, in the same f_nu
    shape convention as the continuum. ``balmer_series_scale`` multiplies
    either anchor.
    """
    n_min = _balmer_series_plan(cfg)["n_min"]
    scale = state["balmer_series_scale"]
    amp, dmu, sig = continuum_tied_series_anchor(state["balmer_norm"], state["balmer_vel"])
    tied = _flambda_shape_to_fnu_mjy_shape(
        wave_rest,
        render_balmer_series(
            wave_rest, amp, dmu, sig, scale, flux_density="flambda", extra_sigma_ln=extra_sigma_ln, n_min=n_min
        ),
        cfg.balmer_fnu_pivot_rest,
    )
    if "balmer_series_hbeta_amp" not in state:
        return tied
    hbeta_amp = jnp.asarray(state["balmer_series_hbeta_amp"], dtype=jnp.float64)
    from_hbeta = render_balmer_series(
        wave_rest,
        hbeta_amp,
        state["balmer_series_hbeta_dmu"],
        state["balmer_series_hbeta_sig"],
        scale,
        flux_density="fnu",
        extra_sigma_ln=extra_sigma_ln,
        n_min=n_min,
    )
    return jnp.where(jnp.sum(jnp.abs(hbeta_amp)) > 0.0, from_hbeta, tied)


def render_joint_feature_state(
    wave_obs,
    redshift,
    state,
    *,
    config: SpectralComponentConfig | None = None,
    feii_template_wave_rest=None,
    feii_template_flux=None,
    bal_continuum_mjy=None,
):
    """Render an already sampled joint-feature state on any observed grid.

    This function is pure: it creates no NumPyro sample or deterministic sites.
    Joint SED/spectrum models can therefore sample the complicated line state
    once and reuse it for spectroscopy and broadband-filter projection.
    """
    cfg = _as_config(config)
    wave_obs = jnp.asarray(wave_obs, dtype=jnp.float64)
    redshift = jnp.maximum(jnp.asarray(redshift, dtype=jnp.float64), 0.0)
    wave_rest = wave_obs / jnp.maximum(1.0 + redshift, 1.0e-8)

    line_broad = jnp.zeros_like(wave_obs)
    line_narrow = jnp.zeros_like(wave_obs)
    amps = jnp.asarray(state.get("line_amp_per_component", jnp.zeros(0)), dtype=jnp.float64)
    if cfg.use_lines and amps.size:
        mus = jnp.asarray(state["line_mu_per_component"], dtype=jnp.float64)
        sigs = jnp.asarray(state["line_sig_per_component"], dtype=jnp.float64)
        broad_mask = jnp.asarray(state["line_broad_mask_per_component"], dtype=jnp.float64)
        _, line_broad, line_narrow, _ = _split_many_gauss_lnlam(
            jnp.log(jnp.maximum(wave_rest, 1.0e-30)), amps, mus, sigs, broad_mask
        )

    feii = jnp.zeros_like(wave_obs)
    if (
        cfg.use_feii
        and feii_template_wave_rest is not None
        and feii_template_flux is not None
        and "feii_norm" in state
    ):
        render_template_wave = jnp.asarray(feii_template_wave_rest, dtype=jnp.float64)
        if _is_feii_basis(feii_template_flux):
            basis = jnp.asarray(feii_template_flux, dtype=jnp.float64)
            weights = state.get("feii_basis_weights")
            if weights is None:
                weights = _feii_basis_mean_weights(cfg, basis.shape[0])
            render_template_flux = mix_feii_basis(basis, weights)
        else:
            render_template_flux = jnp.asarray(feii_template_flux, dtype=jnp.float64) * feii_optical_scale(
                render_template_wave, state.get("feii_log_op_over_uv", 0.0)
            )
        feii_flambda = _fe_template_component(
            wave_rest,
            render_template_wave,
            render_template_flux,
            state["feii_norm"],
            state["feii_fwhm"],
            state["feii_shift"],
            convolution_method=cfg.broadening_convolution,
        )
        feii = _flambda_shape_to_fnu_mjy_shape(wave_rest, feii_flambda, cfg.feii_fnu_pivot_rest)

    balmer = jnp.zeros_like(wave_obs)
    if cfg.use_balmer_continuum and "balmer_norm" in state:
        balmer_flambda = _balmer_continuum_jax(
            wave_rest,
            state["balmer_norm"],
            15000.0,
            state["balmer_tau"],
            state["balmer_vel"],
            convolution_method=cfg.broadening_convolution,
        )
        balmer = _flambda_shape_to_fnu_mjy_shape(wave_rest, balmer_flambda, cfg.balmer_fnu_pivot_rest)
    balmer_series = jnp.zeros_like(wave_obs)
    if cfg.use_balmer_continuum and "balmer_series_scale" in state and "balmer_norm" in state:
        balmer_series = _render_balmer_series_state(wave_rest, state, cfg)
        balmer = balmer + balmer_series

    raw_custom = _render_custom_components(wave_obs, wave_rest, state, cfg)
    absorbed = _apply_bal_absorption(
        wave_obs,
        raw_custom,
        state,
        cfg,
        line_broad=line_broad,
        line_narrow=line_narrow,
        feii=feii,
        balmer=balmer,
        bal_continuum_mjy=bal_continuum_mjy,
    )

    return {
        "lines": absorbed["line_broad"] + absorbed["line_narrow"],
        "line_broad": absorbed["line_broad"],
        "line_narrow": absorbed["line_narrow"],
        "feii": absorbed["feii"],
        "balmer": absorbed["balmer"],
        "balmer_series": balmer_series * absorbed["bal_transmission"],
        "custom_continuum": absorbed["custom_continuum"],
        "custom": absorbed["custom"],
        "bal_transmission": absorbed["bal_transmission"],
        "bal_decrement": absorbed["bal_decrement"],
        "bal_component_transmissions": absorbed["bal_component_transmissions"],
    }


def evaluate_joint_spectral_components(
    wave_obs,
    redshift,
    continuum_mjy,
    *,
    config: SpectralComponentConfig | None = None,
    feii_template_wave_rest=None,
    feii_template_flux=None,
    site_prefix: str = "spectral",
    feature_amplitude_scale=1.0,
    instrumental_sigma_ln=None,
    bal_continuum_mjy=None,
    instrument_index=None,
    pixel_padding=None,
    variability_factors=None,
):
    """Evaluate shared spectral components around an external continuum.

    Parameters
    ----------
    wave_obs
        Observed-frame wavelength grid in Angstrom.
    redshift
        Source redshift.
    continuum_mjy
        External continuum prediction on ``wave_obs`` in mJy. In a joint
        grahspj fit this is the shared AGN+host continuum.
    instrumental_sigma_ln
        Optional static Gaussian instrumental sigma in ln(wavelength), scalar or
        per pixel of ``wave_obs`` (``1 / (2.3548 R)``). Lines, Fe II, and Balmer
        continuum are convolved with it on this grid only; sampled widths and
        the returned per-component line state stay intrinsic. Zero or None
        leaves the model unconvolved.
    site_prefix
        Prefix for the NumPyro sample-site names.
    feature_amplitude_scale
        Multiplicative calibration of the reference observed spectrum. Line,
        Fe II, and Balmer amplitudes are sampled in that observed coordinate
        system and divided by this value before being added to the intrinsic
        continuum. The default of one preserves standalone behavior.
    bal_continuum_mjy
        Compact AGN continuum subject to BAL absorption. If omitted, the full
        supplied continuum is used for backward compatibility.
    instrument_index
        Optional static spectrum index of each pixel; needed when
        ``instrumental_sigma_ln`` is traced.
    pixel_padding
        Optional boolean array marking padding pixels appended to give spectra a
        common length (batched fits); they are left out of the tilt pivot.
    variability_factors
        Optional mapping of per-pixel multiplicative factors for the epoch of
        each pixel, with keys ``line_broad``, ``feii`` and ``balmer``. They scale
        the evaluated components (AGN variability relative to the sampled
        reference state). The sampled amplitudes in ``state`` stay at the
        reference state, and the unscaled Fe II is returned as
        ``feii_reference``.
    feii_template_wave_rest, feii_template_flux
        Rest-frame Fe II template sampled as an f_lambda-shaped relative
        spectrum. The evaluated Fe II component is converted to f_nu shape
        before being added to the mJy continuum. A 2D ``feii_template_flux``
        of shape (K, n) is a K-component Fe II basis: K - 1 logits
        (``<site_prefix>_feii_basis_logit``) set the basis weights in place of
        the optical-to-UV ratio, with ``config.feii_basis_mean_weights`` as the
        reference weights.

    config : SpectralComponentConfig or None
        Component configuration; None uses defaults.

    Returns
    -------
    dict
        JAX arrays for total model and individual component contributions in
        mJy. The function samples NumPyro parameters with names prefixed by
        ``site_prefix`` so it can run inside a larger joint model.
    """
    cfg = _as_config(config)
    wave_obs = jnp.asarray(wave_obs, dtype=jnp.float64)
    continuum_mjy = jnp.asarray(continuum_mjy, dtype=jnp.float64)
    redshift = jnp.maximum(jnp.asarray(redshift, dtype=jnp.float64), 0.0)
    wave_rest = wave_obs / jnp.maximum(1.0 + redshift, 1.0e-8)
    sigma_inst_ln = _instrumental_sigma_pixels(instrumental_sigma_ln, wave_obs)
    feature_amplitude_scale = jnp.maximum(
        jnp.asarray(feature_amplitude_scale, dtype=jnp.float64),
        1.0e-12,
    )

    calibration = jnp.ones_like(wave_obs)
    if cfg.multiplicative_tilt:
        tilt = numpyro.sample(f"{site_prefix}_continuum_tilt", dist.Normal(0.0, 0.1))
        pivot_wave = wave_obs if pixel_padding is None else jnp.where(jnp.asarray(pixel_padding), jnp.nan, wave_obs)
        pivot = jnp.maximum(jnp.nanmedian(pivot_wave), 1.0)
        calibration = _positive_multiplicative_calibration(tilt * jnp.log(wave_obs / pivot))

    continuum_model = calibration * continuum_mjy
    bal_continuum_model = calibration * (
        continuum_mjy
        if bal_continuum_mjy is None
        else jnp.asarray(bal_continuum_mjy, dtype=jnp.float64)
    )
    line_model = jnp.zeros_like(wave_obs)
    line_broad_model = jnp.zeros_like(wave_obs)
    line_narrow_model = jnp.zeros_like(wave_obs)
    line_diagnostics = {}
    if cfg.use_lines:
        if cfg.tied_lines and cfg.line_centers_rest is None:
            line_model, line_broad_model, line_narrow_model, line_diagnostics = _evaluate_tied_line_components(
                wave_rest,
                cfg,
                site_prefix=site_prefix,
                feature_amplitude_scale=feature_amplitude_scale,
                instrumental_sigma_ln=sigma_inst_ln,
            )
        else:
            line_model, line_broad_model, line_narrow_model, line_diagnostics = _evaluate_simple_line_components(
                wave_rest,
                continuum_model,
                cfg,
                site_prefix=site_prefix,
                feature_amplitude_scale=feature_amplitude_scale,
                instrumental_sigma_ln=sigma_inst_ln,
            )

    feii_model = jnp.zeros_like(wave_obs)
    if cfg.use_feii and feii_template_wave_rest is not None and feii_template_flux is not None:
        feii_norm_observed = _sample_standardizable_feature_prior(
            f"{site_prefix}_feii_norm",
            dist.LogNormal(jnp.log(1.0e-3), 2.0),
        )
        feii_norm = feii_norm_observed / feature_amplitude_scale
        feii_fwhm = _sample_standardizable_feature_prior(
            f"{site_prefix}_feii_fwhm",
            TruncatedLogNormal(jnp.log(max(cfg.feii_fwhm_kms_default, 1.0)), 0.4, cfg.feii_fwhm_kms_max),
        )
        feii_shift = _sample_standardizable_feature_prior(
            f"{site_prefix}_feii_shift",
            dist.TruncatedNormal(0.0, 0.01, low=-cfg.feii_shift_max, high=cfg.feii_shift_max),
        )
        sampled_template_wave = jnp.asarray(feii_template_wave_rest, dtype=jnp.float64)
        feii_shape_state = {}
        if _is_feii_basis(feii_template_flux):
            # K-component basis: K - 1 free logits set the basis weights, which
            # sum to one and equal the mean weights at zero logits. The mixed
            # basis is broadened and shifted like a single template, so width
            # and shift stay shared.
            feii_basis = jnp.asarray(feii_template_flux, dtype=jnp.float64)
            n_basis = int(feii_basis.shape[0])
            if n_basis > 1:
                feii_basis_logit = numpyro.sample(
                    f"{site_prefix}_feii_basis_logit",
                    dist.Normal(0.0, 1.0).expand([n_basis - 1]).to_event(1),
                )
            else:
                feii_basis_logit = jnp.zeros((0,), dtype=jnp.float64)
            feii_weights = feii_basis_weights(feii_basis_logit, _feii_basis_mean_weights(cfg, n_basis))
            sampled_template_flux = mix_feii_basis(feii_basis, feii_weights)
            feii_shape_state = {"feii_basis_logit": feii_basis_logit, "feii_basis_weights": feii_weights}
        else:
            # Free optical-to-UV Fe II ratio. The UV piece keeps the template scale
            # and the optical piece (redward of FEII_UV_OPTICAL_SPLIT_A) is scaled by
            # exp(feii_log_op_over_uv). Width and shift stay shared.
            feii_log_op_over_uv = _sample_standardizable_feature_prior(
                f"{site_prefix}_feii_log_op_over_uv",
                dist.Normal(0.0, 1.0),
            )
            sampled_template_flux = jnp.asarray(feii_template_flux, dtype=jnp.float64) * feii_optical_scale(
                sampled_template_wave, feii_log_op_over_uv
            )
            feii_shape_state = {"feii_log_op_over_uv": feii_log_op_over_uv}
        # Fe II widths are FWHM; add the instrumental FWHM in quadrature.
        feii_flambda_shape = _broaden_per_instrument(
            lambda sigma_inst: _fe_template_component(
                wave_rest,
                sampled_template_wave,
                sampled_template_flux,
                feii_norm,
                _add_in_quadrature(feii_fwhm, 2.354820045 * C_KMS * sigma_inst),
                feii_shift,
                convolution_method=cfg.broadening_convolution,
            ),
            sigma_inst_ln,
            wave_rest,
            instrument_index,
        )
        feii_model = _flambda_shape_to_fnu_mjy_shape(
            wave_rest,
            feii_flambda_shape,
            cfg.feii_fnu_pivot_rest,
        )

    balmer_model = jnp.zeros_like(wave_obs)
    if cfg.use_balmer_continuum:
        balmer_norm_observed = _sample_standardizable_feature_prior(
            f"{site_prefix}_balmer_norm",
            dist.LogNormal(jnp.log(1.0e-3), 2.0),
        )
        balmer_norm = balmer_norm_observed / feature_amplitude_scale
        balmer_tau = _sample_standardizable_feature_prior(
            f"{site_prefix}_balmer_tau",
            dist.LogNormal(jnp.log(1.0), 0.5),
        )
        balmer_vel = _sample_standardizable_feature_prior(
            f"{site_prefix}_balmer_vel",
            TruncatedLogNormal(
                jnp.log(max(cfg.balmer_velocity_kms_default, 1.0)), 0.4, cfg.balmer_velocity_kms_max
            ),
        )
        # Balmer broadening is a velocity sigma; add the instrumental sigma in quadrature.
        balmer_flambda_shape = _broaden_per_instrument(
            lambda sigma_inst: _balmer_continuum_jax(
                wave_rest,
                balmer_norm,
                15000.0,
                balmer_tau,
                _add_in_quadrature(balmer_vel, C_KMS * sigma_inst),
                convolution_method=cfg.broadening_convolution,
            ),
            sigma_inst_ln,
            wave_rest,
            instrument_index,
        )
        balmer_model = _flambda_shape_to_fnu_mjy_shape(
            wave_rest,
            balmer_flambda_shape,
            cfg.balmer_fnu_pivot_rest,
        )

    # High-order Balmer lines of the broad-line region, tied to the fitted
    # broad H-beta (or, without it, to the Balmer continuum at the edge) with
    # case-B ratios times one scale factor. They are part of the Balmer
    # component and join the continuum at the edge.
    balmer_series_model = jnp.zeros_like(wave_obs)
    balmer_series_state = {}
    if cfg.use_balmer_continuum:
        balmer_series_scale = _sample_standardizable_feature_prior(
            f"{site_prefix}_balmer_series_scale",
            dist.LogNormal(0.0, BALMER_SERIES_SCALE_PRIOR_SIGMA),
        )
        balmer_series_state = {"balmer_series_scale": balmer_series_scale}
        hbeta = _balmer_series_plan(cfg)["hbeta"] if line_diagnostics else None
        if hbeta is not None:
            hbeta_amp, hbeta_dmu, hbeta_sig = hbeta_profile_from_components(
                line_diagnostics["line_amp_per_component"],
                line_diagnostics["line_mu_per_component"],
                line_diagnostics["line_ln_lambda0_per_component"],
                line_diagnostics["line_sig_per_component"],
                hbeta,
            )
            balmer_series_state.update(
                balmer_series_hbeta_amp=hbeta_amp,
                balmer_series_hbeta_dmu=hbeta_dmu,
                balmer_series_hbeta_sig=hbeta_sig,
            )
        render_state = {**balmer_series_state, "balmer_norm": balmer_norm, "balmer_vel": balmer_vel}
        balmer_series_model = _broaden_per_instrument(
            lambda sigma_inst: _render_balmer_series_state(wave_rest, render_state, cfg, sigma_inst),
            sigma_inst_ln,
            wave_rest,
            instrument_index,
        )
        balmer_model = balmer_model + balmer_series_model

    feature_state = dict(line_diagnostics)
    raw_custom_models = {}
    sampled_custom_params = {}
    for component in (*cfg.custom_components, *cfg.custom_line_components):
        params = {}
        for name, prior in component.parameter_priors.items():
            parameter_site = custom_component_param_site(component, name)
            full_site = f"{site_prefix}_{parameter_site}"
            if full_site not in sampled_custom_params:
                sampled_custom_params[full_site] = numpyro.sample(full_site, prior)
            params[name] = sampled_custom_params[full_site]
        feature_state[f"custom:{component.prefix}"] = params
        model = jnp.asarray(
            component.evaluate(_custom_wave(wave_obs, wave_rest, component), params, component.metadata),
            dtype=jnp.float64,
        )
        raw_custom_models[component.output_name] = model

    absorbed = _apply_bal_absorption(
        wave_obs,
        raw_custom_models,
        feature_state,
        cfg,
        line_broad=line_broad_model,
        line_narrow=line_narrow_model,
        feii=feii_model,
        balmer=balmer_model,
        bal_continuum_mjy=bal_continuum_model,
    )
    custom_models = absorbed["custom"]
    custom_continuum_model = absorbed["custom_continuum"]
    line_broad_model = absorbed["line_broad"]
    line_narrow_model = absorbed["line_narrow"]
    feii_model = absorbed["feii"]
    feii_reference_model = feii_model
    balmer_model = absorbed["balmer"]
    balmer_series_model = balmer_series_model * absorbed["bal_transmission"]
    if variability_factors is not None:
        line_broad_model = variability_factors.get("line_broad", 1.0) * line_broad_model
        feii_model = variability_factors.get("feii", 1.0) * feii_model
        balmer_model = variability_factors.get("balmer", 1.0) * balmer_model
        balmer_series_model = variability_factors.get("balmer", 1.0) * balmer_series_model
    # Apply instrumental throughput after epoch response and absorption.
    # Keep the latent feature amplitudes used for photometry unchanged.
    line_broad_model = calibration * line_broad_model
    line_narrow_model = calibration * line_narrow_model
    feii_model = calibration * feii_model
    feii_reference_model = calibration * feii_reference_model
    balmer_model = calibration * balmer_model
    balmer_series_model = calibration * balmer_series_model
    custom_continuum_model = calibration * custom_continuum_model
    custom_models = {k: calibration * v for k, v in custom_models.items()}
    line_model = line_broad_model + line_narrow_model
    continuum_model = continuum_model + custom_continuum_model
    total = continuum_model + line_model + feii_model + balmer_model
    for component in (*cfg.custom_components, *cfg.custom_line_components):
        numpyro.deterministic(
            f"{site_prefix}_{component.deterministic_site_name}",
            custom_models[component.output_name],
        )
    numpyro.deterministic(f"{site_prefix}_continuum_model", continuum_model)
    numpyro.deterministic(f"{site_prefix}_line_model", line_model)
    numpyro.deterministic(f"{site_prefix}_line_model_broad", line_broad_model)
    numpyro.deterministic(f"{site_prefix}_line_model_narrow", line_narrow_model)
    for name, value in line_diagnostics.items():
        if name in _STATIC_LINE_STATE_KEYS:
            continue
        numpyro.deterministic(f"{site_prefix}_{name}", value)
    numpyro.deterministic(f"{site_prefix}_feii_model", feii_model)
    if cfg.use_feii and _is_feii_basis(feii_template_flux) and feii_template_wave_rest is not None:
        numpyro.deterministic(f"{site_prefix}_feii_basis_weights", feii_shape_state["feii_basis_weights"])
    numpyro.deterministic(f"{site_prefix}_balmer_model", balmer_model)
    if balmer_series_state:
        numpyro.deterministic(f"{site_prefix}_balmer_series_model", balmer_series_model)
    numpyro.deterministic(f"{site_prefix}_bal_transmission", absorbed["bal_transmission"])
    numpyro.deterministic(f"{site_prefix}_bal_decrement", absorbed["bal_decrement"])
    numpyro.deterministic(f"{site_prefix}_total_model", total)
    if cfg.use_feii and feii_template_wave_rest is not None and feii_template_flux is not None:
        feature_state.update(
            feii_norm=feii_norm,
            feii_fwhm=feii_fwhm,
            feii_shift=feii_shift,
            **feii_shape_state,
        )
    if cfg.use_balmer_continuum:
        feature_state.update(balmer_norm=balmer_norm, balmer_tau=balmer_tau, balmer_vel=balmer_vel)
        feature_state.update(balmer_series_state)
    return {
        "total": total,
        "continuum": continuum_model,
        "lines": line_model,
        "line_broad": line_broad_model,
        "line_narrow": line_narrow_model,
        "feii": feii_model,
        "feii_reference": feii_reference_model,
        "balmer": balmer_model,
        "balmer_series": balmer_series_model,
        "custom_continuum": custom_continuum_model,
        "custom": custom_models,
        "bal_transmission": absorbed["bal_transmission"],
        "bal_decrement": absorbed["bal_decrement"],
        "bal_component_transmissions": absorbed["bal_component_transmissions"],
        "state": feature_state,
    }
