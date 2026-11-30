"""K-component Fe II basis: loading, parameterization and every model path.

A basis is K nonnegative f_lambda spectra on one rest wavelength grid. The
Fe II amplitude ``feii_norm`` keeps its meaning, and K - 1 logits with a
Normal(0, 1) prior set the basis weights
``softmax(log(mean_weights) + [logits, 0])``. The default jaxqsofit composite
keeps its own parameterization (``feii_log_op_over_uv``); the bit-identical
check of the composite against the branch base is
``benchmarks/feii_composite_regression.py``.
"""

from importlib import resources
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from numpyro.handlers import seed, substitute, trace
from numpyro.infer import SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoDelta
from numpyro.infer.util import log_density

from jaxsedfit.config import AGNConfig, FeIITemplate, validate_feii_basis
from jaxsedfit.context.build import build_model_context
from jaxsedfit.context.templates import (
    FEII_OPTICAL_BAND_MEAN,
    _TEMPLATE_CACHE,
    _feii_band_mean,
    _load_templates,
)
from jaxsedfit.spectral.model import (
    C_KMS,
    FEII_UV_OPTICAL_SPLIT_A,
    FSPSTemplateGrid,
    _fe_template_component,
    feii_basis_weights,
    mix_feii_basis,
    qso_fsps_joint_model,
    reconstruct_posterior_components,
)
from jaxsedfit.spectral.api import (
    SpectralComponentConfig,
    evaluate_joint_spectral_components,
    render_joint_feature_state,
)

from test_model_assembly import _cfg, _deterministic_trace, _fixed_component_data, _patch_ssp

BASIS_WAVE = np.geomspace(2000.0, 7000.0, 3000)
MEAN_WEIGHTS = np.array([0.5, 0.3, 0.2])


def _line(center, width=8.0):
    return np.exp(-0.5 * ((BASIS_WAVE - center) / width) ** 2)


def _synthetic_basis():
    """Three nonnegative spectra with separate narrow features."""
    return np.vstack(
        [
            _line(2500.0) + 0.5 * _line(2700.0),
            _line(4560.0) + 0.7 * _line(5200.0),
            0.6 * _line(3200.0, 20.0) + 0.4 * _line(6100.0, 20.0),
        ]
    )


def _config(**kwargs):
    return SpectralComponentConfig(
        use_lines=False,
        use_feii=True,
        broadening_convolution="direct",
        feii_fnu_pivot_rest=4575.0,
        feii_basis_mean_weights=kwargs.pop("mean_weights", MEAN_WEIGHTS),
        **kwargs,
    )


def _evaluate(values, wave_obs, basis=None, config=None, wave=BASIS_WAVE):
    basis = _synthetic_basis() if basis is None else basis
    fn = substitute(seed(evaluate_joint_spectral_components, jax.random.PRNGKey(0)), data=values)
    tr = trace(fn).get_trace(
        wave_obs=wave_obs,
        redshift=0.0,
        continuum_mjy=np.zeros_like(wave_obs),
        config=_config() if config is None else config,
        feii_template_wave_rest=wave,
        feii_template_flux=basis,
    )
    return tr


def _numpy_broaden(wave_out, wave, flux, fwhm_kms, base_fwhm_kms=900.0):
    """Direct Gaussian broadening in ln(wavelength), independent of the JAX code."""
    min_fwhm = 1.01 * base_fwhm_kms
    transition = max(0.01 * base_fwhm_kms, 10.0)
    x = (fwhm_kms - min_fwhm) / transition
    fwhm_total = min_fwhm + transition * (x + np.log1p(np.exp(-x)))
    sigma_ln = np.sqrt(fwhm_total**2 - base_fwhm_kms**2) / (2.0 * np.sqrt(2.0 * np.log(2.0))) / C_KMS
    ln_wave = np.log(wave)
    ln_out = np.log(wave_out)[:, None]
    kernel = np.exp(-0.5 * ((ln_out - ln_wave[None, :]) / sigma_ln) ** 2)
    dln = np.gradient(ln_wave)
    return (kernel * flux[None, :] * dln[None, :]).sum(axis=1) / (np.sqrt(2.0 * np.pi) * sigma_ln)


def _fnu_shape(wave, pivot=4575.0):
    return (wave / pivot) ** 2


# --- loading and validation -------------------------------------------------


def _load(feii_template):
    _TEMPLATE_CACHE.clear()
    holder = SimpleNamespace(
        agn=AGNConfig(fit_agn=True, feii_template=feii_template),
        spectroscopy_list=[],
        galaxy=SimpleNamespace(fit_host=False, use_energy_balance=False, dust_alpha=2.0),
    )
    return _load_templates(holder)


def test_desi_basis_loads_is_learned_and_has_no_template_outside_its_range():
    path = resources.files("jaxsedfit").joinpath("resources/templates/feii_desi_nmf.npz")
    with np.load(str(path)) as data:
        assert str(data["status"]) in ("PRELIMINARY", "RELEASE")
        assert "no template" in str(data["provenance"])
        validate_feii_basis(data["wave"], data["basis"], data["mean_weights"])
        lo, hi = (float(x) for x in data["learned_range"])
        outside = (data["wave"] < lo) | (data["wave"] > hi)
        # No template enters the basis: zero outside the learned rest range.
        assert np.all(np.asarray(data["basis"])[:, outside] == 0.0)
        k = data["basis"].shape[0]

    templates = _load(FeIITemplate(name="desi_nmf"))
    basis, weights = templates.feii_basis, templates.feii_mean_weights
    assert basis.shape == (k, templates.feii_wave.size)
    assert np.all(np.diff(templates.feii_wave) > 0.0)
    assert np.all(basis >= 0.0)
    assert np.sum(weights) == pytest.approx(1.0)
    # The single template is the basis summed at the mean weights, with the composite's amplitude convention.
    np.testing.assert_allclose(templates.feii_lumin, weights @ basis, rtol=1e-12)
    assert _feii_band_mean(templates.feii_wave, templates.feii_lumin) == pytest.approx(FEII_OPTICAL_BAND_MEAN, rel=1e-6)
    # It is not built from the composite: its shape differs from the composite's.
    composite = _load(FeIITemplate())
    on_both = (templates.feii_wave > 2300.0) & (templates.feii_wave < 5500.0)
    comp_on = np.interp(templates.feii_wave[on_both], composite.feii_wave, composite.feii_lumin)
    assert np.corrcoef(comp_on, templates.feii_lumin[on_both])[0, 1] < 0.99


def test_single_template_fe_ii_is_deprecated():
    from jaxsedfit.context.templates import _TEMPLATE_CACHE

    _TEMPLATE_CACHE.clear()
    with pytest.warns(DeprecationWarning, match="desi_nmf"):
        _load(FeIITemplate())
    _TEMPLATE_CACHE.clear()
    wave = np.linspace(2000.0, 6000.0, 50)
    with pytest.warns(DeprecationWarning, match="inline single"):
        _load(FeIITemplate(name="mine", wave=wave, lumin=np.ones(50), wavelength_unit="angstrom"))
    _TEMPLATE_CACHE.clear()
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        _load(FeIITemplate(name="desi_nmf"))


def test_inline_basis_is_normalized_and_validated():
    basis = _synthetic_basis()
    tmpl = FeIITemplate(name="mine", wave=BASIS_WAVE, basis=basis, mean_weights=[5.0, 3.0, 2.0], wavelength_unit="angstrom")
    AGNConfig(feii_template=tmpl).validate()
    templates = _load(tmpl)
    np.testing.assert_allclose(templates.feii_mean_weights, MEAN_WEIGHTS)
    scale = templates.feii_basis[0].max() / basis[0].max()
    np.testing.assert_allclose(templates.feii_basis, scale * basis, rtol=1e-12)
    assert _feii_band_mean(templates.feii_wave, templates.feii_lumin) == pytest.approx(FEII_OPTICAL_BAND_MEAN, rel=1e-12)

    bad = [
        dict(basis=-basis),
        dict(basis=basis[:, :-1]),
        dict(basis=basis, mean_weights=[1.0, 1.0]),
        dict(basis=basis, mean_weights=[1.0, 0.0, 1.0]),
        dict(basis=basis, lumin=basis[0]),
        dict(lumin=basis[0], mean_weights=[1.0]),
    ]
    for kwargs in bad:
        with pytest.raises(ValueError):
            AGNConfig(feii_template=FeIITemplate(wave=BASIS_WAVE, wavelength_unit="angstrom", **kwargs)).validate()
    with pytest.raises(ValueError, match="Unsupported Fe II template"):
        _load(FeIITemplate(name="no_such_basis"))


def test_basis_weights_are_softmax_centered_on_the_mean_weights():
    np.testing.assert_allclose(feii_basis_weights(np.zeros(2), MEAN_WEIGHTS), MEAN_WEIGHTS, rtol=1e-14)
    logits = np.array([0.7, -1.2])
    expected = MEAN_WEIGHTS * np.exp(np.append(logits, 0.0))
    np.testing.assert_allclose(feii_basis_weights(logits, MEAN_WEIGHTS), expected / expected.sum(), rtol=1e-14)
    batch = np.array([[0.0, 0.0], [0.7, -1.2]])
    assert feii_basis_weights(batch, MEAN_WEIGHTS).shape == (2, 3)
    np.testing.assert_allclose(feii_basis_weights(np.zeros(0), [2.0]), [1.0])


# --- spectral components (joint and spectrum-only fits) --------------------


def test_spectral_component_renders_the_weighted_broadened_sum():
    wave_obs = np.geomspace(2300.0, 6600.0, 900)
    logits = np.array([0.4, -0.8])
    values = {
        "spectral_feii_norm": 2.0,
        "spectral_feii_fwhm": 4000.0,
        "spectral_feii_shift": 0.0,
        "spectral_feii_basis_logit": logits,
    }
    tr = _evaluate(values, wave_obs)
    assert tr["spectral_feii_basis_logit"]["value"].shape == (2,)
    assert "spectral_feii_log_op_over_uv" not in tr
    weights = np.asarray(tr["spectral_feii_basis_weights"]["value"])
    raw = MEAN_WEIGHTS * np.exp(np.append(logits, 0.0))
    np.testing.assert_allclose(weights, raw / raw.sum(), rtol=1e-12)

    model = np.asarray(tr["spectral_feii_model"]["value"])
    mix = weights @ _synthetic_basis()
    expected = 2.0 * _numpy_broaden(wave_obs, BASIS_WAVE, mix, 4000.0) * _fnu_shape(wave_obs)
    np.testing.assert_allclose(model, expected, rtol=0.0, atol=2e-3 * expected.max())
    # Broadening is linear: the mixed basis equals the weighted sum of broadened spectra.
    per_component = sum(
        w * np.asarray(_fe_template_component(wave_obs, BASIS_WAVE, b, 2.0, 4000.0, 0.0, convolution_method="direct"))
        for w, b in zip(weights, _synthetic_basis())
    )
    np.testing.assert_allclose(model, per_component * _fnu_shape(wave_obs), rtol=1e-10, atol=1e-14)


def test_logits_move_the_shape_and_feii_norm_the_amplitude():
    wave_obs = np.geomspace(2300.0, 6600.0, 600)
    base = {"spectral_feii_norm": 1.0, "spectral_feii_fwhm": 3000.0, "spectral_feii_shift": 0.0}

    def model(norm, logits):
        tr = _evaluate({**base, "spectral_feii_norm": norm, "spectral_feii_basis_logit": np.asarray(logits)}, wave_obs)
        return np.asarray(tr["spectral_feii_model"]["value"])

    ref = model(1.0, [0.0, 0.0])
    np.testing.assert_allclose(model(3.0, [0.0, 0.0]), 3.0 * ref, rtol=1e-12)
    shifted = model(1.0, [2.0, 0.0])
    uv = (wave_obs > 2400.0) & (wave_obs < 2800.0)
    optical = (wave_obs > 4400.0) & (wave_obs < 5300.0)
    ratio_ref = ref[uv].sum() / ref[optical].sum()
    ratio_shifted = shifted[uv].sum() / shifted[optical].sum()
    assert ratio_shifted / ratio_ref == pytest.approx(np.exp(2.0), rel=1e-6)


def test_rerendered_feature_state_equals_the_sampled_model():
    wave_obs = np.geomspace(2300.0, 6600.0, 500)
    config = _config()
    values = {
        "spectral_feii_norm": 1.5,
        "spectral_feii_fwhm": 2500.0,
        "spectral_feii_shift": 0.002,
        "spectral_feii_basis_logit": np.array([-0.3, 0.9]),
    }
    fn = substitute(seed(evaluate_joint_spectral_components, jax.random.PRNGKey(0)), data=values)
    result = fn(
        wave_obs=wave_obs,
        redshift=0.0,
        continuum_mjy=np.zeros_like(wave_obs),
        config=config,
        feii_template_wave_rest=BASIS_WAVE,
        feii_template_flux=_synthetic_basis(),
    )
    state = result["state"]
    assert set(("feii_basis_logit", "feii_basis_weights")) <= set(state)
    assert "feii_log_op_over_uv" not in state
    rendered = render_joint_feature_state(
        wave_obs, 0.0, state, config=config, feii_template_wave_rest=BASIS_WAVE, feii_template_flux=_synthetic_basis()
    )
    np.testing.assert_allclose(np.asarray(rendered["feii"]), np.asarray(result["feii"]), rtol=1e-12, atol=1e-15)
    # Without stored weights the render falls back to the mean weights.
    no_weights = {k: v for k, v in state.items() if k not in ("feii_basis_weights", "feii_basis_logit")}
    at_mean = render_joint_feature_state(
        wave_obs, 0.0, no_weights, config=config, feii_template_wave_rest=BASIS_WAVE, feii_template_flux=_synthetic_basis()
    )
    expected = np.asarray(
        _fe_template_component(wave_obs, BASIS_WAVE, MEAN_WEIGHTS @ _synthetic_basis(), 1.5, 2500.0, 0.002, convolution_method="direct")
    ) * _fnu_shape(wave_obs)
    np.testing.assert_allclose(np.asarray(at_mean["feii"]), expected, rtol=1e-10, atol=1e-15)


def test_two_component_composite_basis_matches_the_composite_parameterization():
    """The composite's UV and optical pieces as a basis span the composite's free ratio."""
    composite = _load(FeIITemplate())
    wave, flux = composite.feii_wave, composite.feii_lumin
    uv = wave < FEII_UV_OPTICAL_SPLIT_A
    pieces = np.vstack([np.where(uv, flux, 0.0), np.where(uv, 0.0, flux)])
    # With equal mean weights, the scaled basis is twice the pieces (band mean of half the optical piece).
    basis = 2.0 * pieces
    wave_obs = np.geomspace(2000.0, 6500.0, 700)
    logit = 0.6
    sigma = 1.0 / (1.0 + np.exp(-logit))
    common = {"spectral_feii_fwhm": 3000.0, "spectral_feii_shift": 0.001}
    basis_model = _evaluate(
        {**common, "spectral_feii_norm": 1.0, "spectral_feii_basis_logit": np.array([logit])},
        wave_obs, basis=basis, wave=wave, config=_config(mean_weights=[0.5, 0.5]),
    )["spectral_feii_model"]["value"]
    composite_model = _evaluate(
        {**common, "spectral_feii_norm": 2.0 * sigma, "spectral_feii_log_op_over_uv": -logit},
        wave_obs, basis=flux, wave=wave, config=_config(mean_weights=None),
    )["spectral_feii_model"]["value"]
    np.testing.assert_allclose(np.asarray(basis_model), np.asarray(composite_model), rtol=1e-10, atol=1e-15)


def test_map_fit_recovers_known_basis_weights():
    wave_obs = np.geomspace(2300.0, 6600.0, 700)
    basis = _synthetic_basis()
    config = _config()
    true_logits = np.array([1.0, -0.7])
    truth = {
        "spectral_feii_norm": 2.0,
        "spectral_feii_fwhm": 3000.0,
        "spectral_feii_shift": 0.0,
        "spectral_feii_basis_logit": true_logits,
    }
    data_tr = _evaluate(truth, wave_obs, config=config)
    clean = np.asarray(data_tr["spectral_feii_model"]["value"])
    true_weights = np.asarray(data_tr["spectral_feii_basis_weights"]["value"])
    sigma = 0.02 * clean.max()
    rng = np.random.default_rng(4)
    observed = clean + rng.normal(scale=sigma, size=clean.size)

    def model():
        result = evaluate_joint_spectral_components(
            wave_obs, 0.0, jnp.zeros_like(wave_obs), config=config,
            feii_template_wave_rest=BASIS_WAVE, feii_template_flux=basis,
        )
        numpyro.sample("obs", dist.Normal(result["total"], sigma), obs=observed)

    guide = AutoDelta(model, init_loc_fn=numpyro.infer.init_to_value(values={
        "spectral_feii_norm": 1.0, "spectral_feii_fwhm": 3000.0, "spectral_feii_shift": 0.0,
        "spectral_feii_basis_logit": np.zeros(2),
    }))
    svi = SVI(model, guide, numpyro.optim.Adam(0.03), Trace_ELBO())
    result = svi.run(jax.random.PRNGKey(0), 1500, progress_bar=False)
    params = guide.median(result.params)
    fitted_weights = np.asarray(feii_basis_weights(params["spectral_feii_basis_logit"], MEAN_WEIGHTS))
    np.testing.assert_allclose(fitted_weights, true_weights, atol=0.03)
    assert float(params["spectral_feii_norm"]) == pytest.approx(2.0, rel=0.05)


# --- standalone spectral model (jaxqsofit) ---------------------------------


def _standalone(fe_kwargs):
    wave = np.geomspace(2300.0, 6600.0, 400)
    flux = 10.0 * (wave / 4000.0) ** -1.5
    grid = FSPSTemplateGrid(
        wave=wave, templates=np.zeros((wave.size, 1)), template_meta=[{}],
        age_grid_gyr=np.ones(1), logzsol_grid=np.zeros(1),
    )

    def model():
        return qso_fsps_joint_model(
            wave, flux, np.full(wave.size, 0.3), {}, {"n_lines": 0, "n_fgroups": 0}, grid,
            use_lines=False, prior_config={"PL_pivot": 4000.0, "convolution_method": "direct"},
            decompose_host=False, fit_fe=True, fit_bc=False, **fe_kwargs,
        )

    return wave, model


def test_standalone_model_runs_with_a_basis_and_reconstructs_it():
    unused = np.array([1000.0, 2000.0])
    fe_kwargs = dict(
        fe_uv_wave=unused, fe_uv_flux=np.zeros(2), fe_op_wave=unused, fe_op_flux=np.zeros(2),
        fe_basis_wave=BASIS_WAVE, fe_basis_flux=_synthetic_basis(), fe_basis_mean_weights=MEAN_WEIGHTS,
    )
    wave, model = _standalone(fe_kwargs)
    tr = trace(seed(model, 1)).get_trace()
    assert "Fe_norm" in tr and "Fe_uv_norm" not in tr and "log_Fe_op_over_uv" not in tr
    assert tr["Fe_basis_logit"]["value"].shape == (2,)
    weights = np.asarray(tr["Fe_basis_weights"]["value"])
    np.testing.assert_allclose(weights, feii_basis_weights(tr["Fe_basis_logit"]["value"], MEAN_WEIGHTS), rtol=1e-12)
    params = {k: s["value"] for k, s in tr.items() if s["type"] == "sample" and not s["is_observed"]}
    assert np.isfinite(float(log_density(model, (), {}, params)[0]))

    fe_total = np.asarray(tr["f_fe_mgii_model"]["value"]) + np.asarray(tr["f_fe_balmer_model"]["value"])
    expected = _fe_template_component(
        wave, BASIS_WAVE, mix_feii_basis(_synthetic_basis(), weights), tr["Fe_norm"]["value"],
        tr["Fe_FWHM"]["value"], tr["Fe_shift"]["value"], convolution_method="direct",
    )
    np.testing.assert_allclose(fe_total, np.asarray(expected), rtol=1e-12, atol=1e-15)
    assert np.all(np.asarray(tr["f_fe_mgii_model"]["value"])[wave >= FEII_UV_OPTICAL_SPLIT_A] == 0.0)

    samples = {k: np.asarray(v)[None] for k, v in params.items()}
    recon = reconstruct_posterior_components(
        wave_out=wave, samples=samples, pred_out=None, age_grid_gyr=(1.0,), logzsol_grid=(0.0,),
        dsps_ssp_fn="unused.h5", prior_config={"PL_pivot": 4000.0, "convolution_method": "direct"},
        fit_poly=False, fit_poly_order=0, fit_reddening=False, decompose_host=False,
        fe_uv_wave=unused, fe_uv_flux=np.zeros(2), fe_op_wave=unused, fe_op_flux=np.zeros(2),
        fe_basis_wave=BASIS_WAVE, fe_basis_flux=_synthetic_basis(), fe_basis_mean_weights=MEAN_WEIGHTS,
    )
    recon_fe = recon["draws"]["Fe_uv"][0] + recon["draws"]["Fe_op"][0]
    np.testing.assert_allclose(recon_fe, fe_total, rtol=1e-10, atol=1e-15)


# --- photometric SED model --------------------------------------------------


def test_photometry_only_basis_uses_mean_weights_and_no_shape_sites(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _cfg(fit_feii_broadening=True)
    cfg.agn.feii_template = FeIITemplate(name="desi_nmf")
    context = build_model_context(cfg)
    templates = context.templates
    expected = np.interp(
        np.asarray(context.rest_wave_jax), templates.feii_wave, templates.feii_mean_weights @ templates.feii_basis,
        left=0.0, right=0.0,
    )
    np.testing.assert_allclose(np.asarray(context.feii_template_on_rest_jax), expected, rtol=1e-14)
    tr = _deterministic_trace(context, _fixed_component_data())
    assert "log_feii_op_over_uv" not in tr
    assert not any("basis_logit" in name for name in tr)
    for name in ("feii_fluxes", "feii_rest_sed"):
        assert np.all(np.isfinite(np.asarray(tr[name]["value"])))
    assert np.any(np.asarray(tr["feii_rest_sed"]["value"]) > 0.0)


def test_joint_basis_photometry_follows_the_spectral_weights(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _cfg(spectroscopy_enabled=True, fit_host=False, n_wave=256)
    cfg.agn.fit_feii = True
    cfg.agn.fit_lines = False
    cfg.agn.use_smart_line_priors = False
    cfg.agn.feii_template = FeIITemplate(name="desi_nmf")
    context = build_model_context(cfg)
    k = context.templates.feii_basis.shape[0]
    data = {**_fixed_component_data(), "spectral_feii_norm": 1.0e-2, "spectral_feii_fwhm": 3000.0, "spectral_feii_shift": 0.0}

    def photometry(logits):
        tr = _deterministic_trace(context, {**data, "spectral_feii_basis_logit": np.asarray(logits)})
        assert "spectral_feii_log_op_over_uv" not in tr and "log_feii_op_over_uv" not in tr
        assert tr["spectral_feii_basis_logit"]["value"].shape == (k - 1,)
        band = np.asarray(tr["spectral_feii_photometry"]["value"]) + np.asarray(
            tr["spectral_extrapolated_feii_photometry"]["value"]
        )
        return band[0], np.asarray(tr["spectral_feii_basis_weights"]["value"])

    # The band Fe II is linear in the spectral basis weights: fit the per-component
    # band fluxes from K logit settings and predict one more. Photometry that
    # ignored the spectral weights (for example, used the mean weights) would fail.
    rng = np.random.default_rng(1)
    settings = [np.zeros(k - 1)] + [rng.uniform(-2.0, 2.0, k - 1) for _ in range(k)]
    bands, weights = zip(*(photometry(logits) for logits in settings))
    bands, weights = np.asarray(bands), np.asarray(weights)
    assert np.all(np.isfinite(bands)) and np.all(bands > 0.0)
    assert abs(bands[1] / bands[0] - 1.0) > 0.02
    per_component = np.linalg.solve(weights[:k], bands[:k])
    assert weights[k] @ per_component == pytest.approx(bands[k], rel=1e-8)
