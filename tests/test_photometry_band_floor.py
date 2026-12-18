"""LikelihoodConfig.photometry_band_floor / _replaces_variability / photometry_band_agn_width (per-band likelihood widths)."""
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


def _chi2(**kw):
    _, d = photometric_loglike(
        pred_fluxes=PRED, obs_fluxes=OBS, obs_errors=ERR, upper_limits=np.zeros(3, bool), data_mask=np.ones(3, bool),
        systematics_width=SW, likelihood_family="gaussian", student_t_df=5.0, agn_component=AGN, agn_bol_lum_w=LBOL,
        agn_nev=CAP, variability_uncertainty=True, attenuation_model_uncertainty=False, transmitted_fraction=np.ones(3),
        lyman_break_uncertainty=False, filter_wavelength=np.array([4000.0, 6000.0, 8000.0]), redshift=0.3,
        agn_systematics_width=AW, return_diagnostics=True, **kw)
    return float(d["chi2"])


def _expected(total_w, agn_w, with_var):
    nev = float(_agn_variability_nev(LBOL, CAP))
    var = ERR ** 2 + (total_w * PRED) ** 2 + (agn_w * AGN) ** 2 + np.where(with_var, nev * AGN ** 2, 0.0)
    return float(np.sum((OBS - PRED) ** 2 / var))


def test_default_unchanged():
    base = _expected(np.full(3, SW), np.full(3, AW), np.ones(3, bool))
    assert np.isclose(_chi2(), base)
    assert np.isclose(_chi2(band_floor_width=np.full(3, np.nan), band_agn_width=np.full(3, np.nan)), base)


def test_floor_replaces_total_width_in_listed_band_only():
    tw = np.array([0.02, SW, SW])
    assert np.isclose(_chi2(band_floor_width=np.array([0.02, np.nan, np.nan])), _expected(tw, np.full(3, AW), np.ones(3, bool)))


def test_floor_can_drop_variability_in_listed_band_only():
    tw = np.array([0.02, SW, SW])
    got = _chi2(band_floor_width=np.array([0.02, np.nan, np.nan]), band_floor_replaces_variability=True)
    assert np.isclose(got, _expected(tw, np.full(3, AW), np.array([False, True, True])))


def test_fixed_agn_width_in_listed_band_only():
    aw = np.array([0.05, AW, AW])
    got = _chi2(band_agn_width=np.array([0.05, np.nan, np.nan]))
    assert np.isclose(got, _expected(np.full(3, SW), aw, np.ones(3, bool)))


def test_diagnostic_sigmas_match_terms():
    _, d = photometric_loglike(
        pred_fluxes=PRED, obs_fluxes=OBS, obs_errors=ERR, upper_limits=np.zeros(3, bool), data_mask=np.ones(3, bool),
        systematics_width=SW, likelihood_family="student_t", student_t_df=5.0, agn_component=AGN, agn_bol_lum_w=LBOL,
        agn_nev=CAP, variability_uncertainty=True, attenuation_model_uncertainty=False, transmitted_fraction=np.ones(3),
        lyman_break_uncertainty=False, filter_wavelength=np.array([4000.0, 6000.0, 8000.0]), redshift=0.3,
        agn_systematics_width=AW, return_diagnostics=True, band_floor_width=np.array([0.01, np.nan, np.nan]))
    assert np.isclose(float(d["sigma_total_flux_width"][0]), 0.01 * PRED[0])
    assert np.isclose(float(d["sigma_total_flux_width"][1]), SW * PRED[1])
    tot = ERR ** 2 + np.asarray(d["sigma_total_flux_width"]) ** 2 + np.asarray(d["sigma_agn_template"]) ** 2 + np.asarray(d["sigma_variability"]) ** 2
    assert np.allclose(np.asarray(d["sigma_total"]) ** 2, tot)


def test_sdss_mean_photometry_defaults():
    from jaxsedfit.config import LikelihoodConfig

    cfg = LikelihoodConfig()
    assert cfg.photometry_band_floor == {f"{b}_sdss": 0.05 for b in "ugriz"}
    assert cfg.photometry_band_agn_width == {f"{b}_sdss": 0.0 for b in "ugriz"}
    assert cfg.photometry_band_floor_replaces_variability
    cfg.photometry_band_floor.clear()
    assert len(LikelihoodConfig().photometry_band_floor) == 5
