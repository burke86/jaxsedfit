import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from jaxsedfit.model.agn_variability import _agn_variability_nev
from jaxsedfit.model.likelihood import photometric_loglike

PRED = np.array([1.0, 2.0, 3.0])
OBS = np.array([1.1, 1.9, 3.3])
ERR = np.array([0.01, 0.02, 0.03])
AGN = np.array([0.8, 1.5, 2.0])
SW, AW, LBOL, CAP = 0.1, 0.15, 1.0e38, 0.1


def _evaluate(**kw):
    return photometric_loglike(
        pred_fluxes=PRED, obs_fluxes=OBS, obs_errors=ERR, upper_limits=np.zeros(3, bool), data_mask=np.ones(3, bool),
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
    assert np.isclose(_chi2(filter_names=("g_other", "Y", "W1")), expected)


def test_sdss_fitted_width_replaces_both_widths_and_epoch_variance():
    for band in "ugriz":
        for index in range(3):
            names = ["W1", "W2", "W3"]
            names[index] = band + "_sdss"
            mask = np.arange(3) == index
            for width in (0.03, 0.05, 0.07):
                expected = _expected(np.where(mask, width, SW), np.where(mask, 0., AW), ~mask)
                assert np.isclose(_chi2(filter_names=names, s_sdss=width), expected)


def test_all_sdss():
    names = ("g_sdss", "r_sdss", "i_sdss")
    for width in (0.03, 0.05, 0.07):
        loglike, diagnostics = _evaluate(filter_names=names, s_sdss=width)
        sigma = np.hypot(ERR, width * PRED)
        expected_chi2 = np.sum(((OBS - PRED) / sigma)**2)
        expected_loglike = -0.5 * expected_chi2 - np.log(np.sqrt(2 * np.pi) * sigma).sum()
        np.testing.assert_allclose(loglike, expected_loglike)
        np.testing.assert_allclose(diagnostics["chi2"], expected_chi2)
        np.testing.assert_allclose(diagnostics["sigma_total"], sigma)
    derivative = jax.jit(jax.grad(lambda width: _evaluate(filter_names=names, s_sdss=width)[0]))(0.05)
    assert np.isfinite(derivative) and derivative != 0.0


def test_sdss_requires_fitted_width():
    import pytest
    with pytest.raises(ValueError, match="s_sdss is required"):
        _chi2(filter_names=("g_sdss", "r_sdss", "i_sdss"))


def test_filter_count_mismatch():
    import pytest
    with pytest.raises(ValueError, match="band count"):
        _chi2(filter_names=("u_sdss",))


def test_sdss_mean_names_reach_every_model_evaluation(monkeypatch):
    from numpyro.handlers import seed, trace
    from jaxsedfit.context.build import build_model_context
    from jaxsedfit.model import sed
    from test_model_assembly import _cfg, _patch_ssp

    _patch_ssp(monkeypatch)
    cfg = _cfg(fit_host=False)
    cfg.photometry.filter_names[0] = cfg.filters.curves[0].name = "r_sdss"
    context = build_model_context(cfg)
    original = sed.photometric_loglike
    calls = []

    def record(**kw):
        calls.append((tuple(kw.get("filter_names", ())), kw["s_sdss"]))
        return original(**kw)

    monkeypatch.setattr(sed, "photometric_loglike", record)
    model_trace = trace(seed(sed.grahsp_photometric_model, 0)).get_trace(context)
    site = model_trace["s_sdss"]
    assert site["type"] == "sample" and site["value"].shape == () and site["value"] > 0
    assert calls and all(names == ("r_sdss",) and width == site["value"] for names, width in calls)
    assert "photometry_sigma_total" in model_trace

    cfg.photometry.filter_names[0] = cfg.filters.curves[0].name = "other"
    context = build_model_context(cfg)
    model_trace = trace(seed(sed.grahsp_photometric_model, 0)).get_trace(context)
    assert "s_sdss" not in model_trace
