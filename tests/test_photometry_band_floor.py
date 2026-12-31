import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from jaxsedfit.config import PhotometryData
from jaxsedfit.model.agn_variability import _agn_variability_nev
from jaxsedfit.model.likelihood import photometric_loglike

PRED = np.array([1.0, 2.0, 3.0])
OBS = np.array([1.1, 1.9, 3.3])
ERR = np.array([0.01, 0.02, 0.03])
AGN = np.array([0.8, 1.5, 2.0])
SW, AW, LBOL, CAP = 0.1, 0.15, 1.0e38, 0.1


def _evaluate(*, names=("u_sdss", "r_sdss", "i_sdss"), flags=None, pred=PRED, upper=None, **kw):
    data = PhotometryData(names, PRED, ERR, time_averaged=flags)
    data.validate()
    upper = np.zeros(3, bool) if upper is None else upper
    return photometric_loglike(
        pred_fluxes=pred, sdss_mean_mask=data.sdss_mean_mask, obs_fluxes=OBS, obs_errors=ERR,
        upper_limits=upper, data_mask=~upper,
        systematics_width=SW, likelihood_family="gaussian", student_t_df=5.0, agn_component=AGN, agn_bol_lum_w=LBOL,
        agn_nev=CAP, variability_uncertainty=True, attenuation_model_uncertainty=False, transmitted_fraction=np.ones(3),
        lyman_break_uncertainty=False, filter_wavelength=np.array([4000.0, 6000.0, 8000.0]), redshift=0.3,
        agn_systematics_width=AW, return_diagnostics=True, **kw)


def _chi2(**kw):
    return float(_evaluate(**kw)[1]["chi2"])


def _expected(total_w, agn_w, with_var):
    nev = float(_agn_variability_nev(LBOL, CAP))
    var = ERR ** 2 + (total_w * PRED) ** 2 + (agn_w * AGN) ** 2 + np.where(with_var, nev * AGN ** 2, 0.0)
    return float(np.sum((OBS - PRED) ** 2 / var))


def test_unrelated_filters_keep_their_noise():
    expected = _expected(SW, AW, True)
    assert np.isclose(_chi2(), expected)
    assert np.isclose(_chi2(names=("g_other", "Y", "W1"), flags=[True] * 3), expected)


def test_sdss_fitted_width_replaces_both_widths_and_epoch_variance():
    for band in "ugriz":
        for index in range(3):
            names = ["W1", "W2", "W3"]
            names[index] = band + "_sdss"
            mask = np.arange(3) == index
            for width in (0.03, 0.05, 0.07):
                expected = _expected(np.where(mask, width, SW), np.where(mask, 0., AW), ~mask)
                assert np.isclose(_chi2(names=names, flags=[True] * 3, s_sdss=width), expected)


def test_all_sdss():
    names = ("g_sdss", "r_sdss", "i_sdss")
    for width in (0.03, 0.05, 0.07):
        loglike, diagnostics = _evaluate(names=names, flags=[True] * 3, s_sdss=width)
        sigma = np.hypot(ERR, width * PRED)
        expected_chi2 = np.sum(((OBS - PRED) / sigma)**2)
        expected_loglike = -0.5 * expected_chi2 - np.log(np.sqrt(2 * np.pi) * sigma).sum()
        np.testing.assert_allclose(loglike, expected_loglike)
        np.testing.assert_allclose(diagnostics["chi2"], expected_chi2)
        np.testing.assert_allclose(diagnostics["sigma_total"], sigma)
    derivative = jax.jit(jax.grad(lambda width: _evaluate(names=names, flags=[True] * 3, s_sdss=width)[0]))(0.05)
    assert np.isfinite(derivative) and derivative != 0.0


def test_sdss_requires_fitted_width():
    with pytest.raises(ValueError, match="s_sdss is required"):
        _chi2(flags=[True] * 3)


def test_filter_count_mismatch():
    with pytest.raises(ValueError, match="same length"):
        _chi2(names=("u_sdss",), flags=[True])


@pytest.mark.parametrize("flags", [[True], [1, 0, 1], ["False"] * 3, [False, None, True]])
def test_average_metadata_must_be_one_boolean_per_measurement(flags):
    with pytest.raises(ValueError, match="time_averaged"):
        _evaluate(flags=flags)


def test_mixed_measurements_in_the_same_passband():
    names = ("r_sdss", "r_sdss", "J_2mass")
    mean = np.array([True, False, False])
    flags = [True, False, True]
    kwargs = dict(names=names, flags=flags, s_sdss=0.05)
    actual = _evaluate(**kwargs)[1]["sigma_total"]
    ordinary = _evaluate()[1]["sigma_total"]
    expected = np.where(mean, np.hypot(ERR, 0.05 * PRED), ordinary)
    np.testing.assert_allclose(actual, expected)
    assert np.isclose(_chi2(**kwargs), _expected(np.where(mean, 0.05, SW), np.where(mean, 0., AW), ~mean))


def test_censored_mean_uses_its_fitted_scale_without_counting_as_detection():
    from scipy.stats import norm

    upper = np.array([True, False, False])
    loglike, diag = _evaluate(flags=upper, upper=upper, s_sdss=0.05)
    sigma = np.asarray(diag["sigma_total"])
    np.testing.assert_allclose(sigma[0], np.hypot(ERR[0], 0.05 * PRED[0]))
    expected = norm.logcdf(OBS[0], PRED[0], sigma[0]) + norm.logpdf(OBS[1:], PRED[1:], sigma[1:]).sum()
    np.testing.assert_allclose(loglike, expected)
    assert diag["n_eff"] == 2


def test_catalog_sdss_jit_density_and_gradient_retain_all_variance_terms():
    def run(names):
        def value(pred):
            return _evaluate(names=names, pred=pred)[0]
        return jax.jit(jax.value_and_grad(value))(PRED)

    catalog = run(("u_sdss", "r_sdss", "i_sdss"))
    generic = run(("U", "R", "I"))
    for actual, expected in zip(catalog, generic):
        np.testing.assert_allclose(actual, expected, rtol=1e-12)
        assert np.isfinite(actual).all()


def test_sdss_means_reach_every_model_evaluation(monkeypatch):
    from numpyro.handlers import seed, trace
    from jaxsedfit.context.build import build_model_context
    from jaxsedfit.model import sed
    from test_model_assembly import _cfg, _patch_ssp

    _patch_ssp(monkeypatch)
    cfg = _cfg(fit_host=False)
    cfg.photometry.filter_names[0] = cfg.filters.curves[0].name = "r_sdss"
    model = seed(sed.grahsp_photometric_model, 0)
    assert "s_sdss" not in trace(model).get_trace(build_model_context(cfg))
    cfg.photometry.time_averaged = [True]
    context = build_model_context(cfg)
    original = sed.photometric_loglike
    calls = []

    def record(**kw):
        calls.append((tuple(kw["sdss_mean_mask"]), kw["s_sdss"]))
        return original(**kw)

    monkeypatch.setattr(sed, "photometric_loglike", record)
    model_trace = trace(seed(sed.grahsp_photometric_model, 0)).get_trace(context)
    site = model_trace["s_sdss"]
    assert site["type"] == "sample" and site["value"].shape == () and site["value"] > 0
    assert calls and all(mask == (True,) and width == site["value"] for mask, width in calls)
    assert "photometry_sigma_total" in model_trace

    from jaxsedfit.fitting.batched import _batch_signature

    signature = _batch_signature(cfg)
    cfg.photometry.errors[0] = np.nan
    assert _batch_signature(cfg) != signature
    assert "s_sdss" not in trace(model).get_trace(build_model_context(cfg))
    cfg.photometry.errors[0] = 0.1
    cfg.photometry.filter_names[0] = cfg.filters.curves[0].name = "other"
    context = build_model_context(cfg)
    model_trace = trace(seed(sed.grahsp_photometric_model, 0)).get_trace(context)
    assert "s_sdss" not in model_trace
