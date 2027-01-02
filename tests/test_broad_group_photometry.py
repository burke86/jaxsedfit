import jax
import numpy as np
import pytest
import jax.numpy as jnp
from numpyro.handlers import seed, substitute, trace

from jaxsedfit.fitting.core import JAXSEDFit
from jaxsedfit.model.broad_lines import BROAD_LINE_GROUPS, _group_broad_line_fluxes
from jaxsedfit.model.sed import grahsp_photometric_model
from test_consistent_line_coverage import _run, _config, _site, _PARAMS, fake_ssp


def test_group_by_species_label():
    names = ("MgII_br_1", "MgII_br_2", "CIV_br", "CIII]+SiIII", "HeII_br")
    lines = jnp.array([[1., 2., 4., 8., 16.], [2., 4., 8., 16., 32.]])
    np.testing.assert_array_equal(
        _group_broad_line_fluxes(lines, names), [[3, 4, 8, 16], [6, 8, 16, 32]]
    )
    np.testing.assert_array_equal(_group_broad_line_fluxes(lines, None), [[0, 0, 0, 31], [0, 0, 0, 62]])
    assert BROAD_LINE_GROUPS == ("mgii", "civ", "ciii", "other_broad")
    np.testing.assert_array_equal(
        _group_broad_line_fluxes(jnp.zeros((2, 0)), ()), np.zeros((2, 4))
    )
    with pytest.raises(ValueError, match="names do not match"):
        _group_broad_line_fluxes(lines, names[:3])


def test_joint_group_photometry_conserves_native_total(fake_ssp, monkeypatch):
    context, production, _ = _run(_config(), monkeypatch)
    site = "spectral_broad_group_photometry"
    lightweight = trace(seed(substitute(grahsp_photometric_model, data=_PARAMS), jax.random.PRNGKey(3))).get_trace(
        context, force_component_fluxes=True
    )
    fit = trace(seed(substitute(grahsp_photometric_model, data=_PARAMS), jax.random.PRNGKey(3))).get_trace(context)
    assert site not in fit
    assert site in JAXSEDFit._predictive_return_sites("photometry")
    assert site in JAXSEDFit._predictive_return_sites("plot")
    group = _site(lightweight, site)
    assert group.shape == (3, 4)
    assert np.all(group >= 0.)
    np.testing.assert_allclose(group, _site(production, site), rtol=1e-12, atol=1e-14)
    expected = (
        _site(lightweight, "spectral_line_photometry")
        + _site(lightweight, "spectral_extrapolated_broad_photometry")
        + _site(lightweight, "spectral_extrapolated_narrow_photometry")
        - _site(lightweight, "constant_agn_fluxes")
    )
    np.testing.assert_allclose(group.sum(axis=-1), expected, rtol=1e-10, atol=1e-14)
    # The covered C IV band retains its measured C IV Gaussian contribution;
    # the uncovered Lyman bands are other-broad extrapolations.
    assert group[1, 1] > 0.
    assert group[0, 3] > 0.
    assert group[2, 3] > 0.
    for key in ("pred_fluxes", "spectroscopy_loglike"):
        np.testing.assert_array_equal(_site(lightweight, key), _site(fit, key))
    logprob = lambda tr: tr["photometry_loglike"]["fn"].log_prob(tr["photometry_loglike"]["value"])
    np.testing.assert_array_equal(logprob(lightweight), logprob(fit))


def test_all_named_families_in_extrapolated_and_fitted_bands(fake_ssp, monkeypatch):
    import test_consistent_line_coverage as coverage

    monkeypatch.setattr(coverage, "BANDS_REST", {
        "mgii_band": (2700.0, 2900.0),
        "civ_band": (1480.0, 1620.0),
        "ciii_band": (1810.0, 2010.0),
    })
    # C IV is covered by the spectrum and anchors the other broad
    # families; C III] and Mg II are outside the spectral coverage.
    context, prediction, _ = _run(_config(spec_rest=(1450.0, 1720.0)), monkeypatch)
    group = _site(prediction, "spectral_broad_group_photometry")
    assert group.shape == (3, 4)
    assert np.all(np.diag(group[:, :3]) > 0.)
    total = (
        _site(prediction, "spectral_line_photometry")
        + _site(prediction, "spectral_extrapolated_broad_photometry")
        + _site(prediction, "spectral_extrapolated_narrow_photometry")
        - _site(prediction, "constant_agn_fluxes")
    )
    np.testing.assert_allclose(group.sum(axis=-1), total, rtol=1e-10, atol=1e-14)
    assert "CIII]+SiIII" in context.templates.line_names
