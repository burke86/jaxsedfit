"""Chi-square uses the same fitted scales and mask as each likelihood."""

import numpy as np
import pytest
import jax
import numpyro.distributions as dist
from numpyro.handlers import seed, substitute, trace

from jaxsedfit.config import (
    AGNConfig,
    FilterCurve,
    FilterSet,
    FitConfig,
    GalaxyConfig,
    InferenceConfig,
    LikelihoodConfig,
    NebularConfig,
    Observation,
    PhotometryData,
    PriorConfig,
    SpectroscopyData,
)
from jaxsedfit.model.sed import grahsp_photometric_model
from jaxsedfit.context.build import build_model_context


@pytest.fixture
def _fake_ssp(monkeypatch):
    class _SSPData:
        ssp_lgmet = np.array([-2.0, -1.0, -0.3, 0.0])
        ssp_lg_age_gyr = np.array([-3.0, -2.0, -1.0, 0.0])
        ssp_wave = np.array([100.0, 500.0, 900.0, 2000.0, 5000.0, 10000.0])
        ssp_flux = np.ones((4, 4, 6))

    monkeypatch.setattr("jaxsedfit.context.ssp._SSP_DATA_CACHE", {})
    monkeypatch.setattr("jaxsedfit.context.ssp._HOST_BASIS_CACHE", {})
    monkeypatch.setattr("jaxsedfit.context.ssp._load_ssp_templates", lambda fn: _SSPData())
    monkeypatch.setattr(
        "jaxsedfit.model.sed._shift_and_broaden_single_spectrum_lnlam",
        lambda lnwave, spectrum, v_kms, sigma_kms: spectrum,
    )


def _trace(context, data):
    return trace(
        substitute(seed(grahsp_photometric_model, jax.random.PRNGKey(3)), data=data)
    ).get_trace(context, include_components=False)


def _v(tr, name):
    return float(np.asarray(tr[name]["value"]))


def _agn_scale_cfg(
    phot_fluxes=(1.0, 1.2, 0.9),
    phot_errors=(0.1, 0.1, 0.05),
    fit_host=True,
    spec_fluxes=None,
    spec_errors=None,
    **likelihood_kwargs,
):
    rng = np.random.default_rng(0)
    wave = np.linspace(5000.0, 5040.0, 41)
    return FitConfig(
        observation=Observation(object_id="obj", redshift=0.1),
        photometry=PhotometryData(
            filter_names=["f1", "f2", "f3"], fluxes=list(phot_fluxes), errors=list(phot_errors)
        ),
        filters=FilterSet(
            curves=[
                FilterCurve(name="f1", wave=[1000.0, 2000.0, 3000.0], transmission=[0.0, 1.0, 0.0]),
                FilterCurve(name="f2", wave=[3000.0, 4000.0, 5000.0], transmission=[0.0, 1.0, 0.0]),
                FilterCurve(name="f3", wave=[5000.0, 6000.0, 7000.0], transmission=[0.0, 1.0, 0.0]),
            ]
        ),
        galaxy=GalaxyConfig(
            dsps_ssp_fn="fake_fitted_agn.h5", n_wave=16, fit_host=fit_host, fit_host_kinematics=fit_host
        ),
        agn=AGNConfig(fit_agn=True, fit_lines=False),
        nebular=NebularConfig(enabled=False),
        likelihood=LikelihoodConfig(
            variability_uncertainty=False, fit_spectrum_scale=True, **likelihood_kwargs
        ),
        spectroscopy=SpectroscopyData(
            wave_obs=wave.tolist(),
            fluxes=list(spec_fluxes) if spec_fluxes is not None else (2.0 + 0.3 * rng.standard_normal(41)).tolist(),
            errors=list(spec_errors) if spec_errors is not None else (0.1 + 0.05 * rng.random(41)).tolist(),
            instrument="sdss",
            resolving_power=2000.0,
        ),
        inference=InferenceConfig(map_steps=2),
        prior_config=PriorConfig(stellar_mass=dist.Normal(8.0, 1.0e-6)),
    )


def _agn_latents(context, **overrides):
    tr = trace(seed(grahsp_photometric_model, jax.random.PRNGKey(7))).get_trace(
        context, include_components=False
    )
    latents = {
        k: np.asarray(v["value"])
        for k, v in tr.items()
        if v["type"] == "sample" and not v.get("is_observed", False)
    }
    latents.update({k: np.asarray(v) for k, v in overrides.items()})
    return latents


@pytest.mark.parametrize("width", [0.03, 0.07])
def test_chi2_matches_spectral_and_band_residuals(_fake_ssp, width):
    cfg = _agn_scale_cfg(fit_host=False)
    cfg.photometry.filter_names[0] = cfg.filters.curves[0].name = "g_sdss"
    cfg.photometry.time_averaged = [True] + [False] * (len(cfg.photometry.fluxes) - 1)
    cfg.spectroscopy.mask = [False] + [True] * 40
    context = build_model_context(cfg)
    latents = _agn_latents(context, log_spectrum_scale=np.log(1.6),
                           log_systematics_width=np.log(0.12), log_agn_systematics_width=np.log(0.4))
    latents["s_sdss"] = width

    tr = _trace(context, latents)
    assert not any(k.endswith("_chi2_ref") for k in tr)
    pred = np.asarray(tr["pred_fluxes"]["value"])
    agn = np.asarray(tr["variable_agn_fluxes"]["value"])
    variance = np.square(cfg.photometry.errors) + (0.12 * pred)**2 + (0.4 * agn)**2
    variance[0] = cfg.photometry.errors[0]**2 + (width * pred[0])**2
    np.testing.assert_allclose(tr["photometry_sigma_total"]["value"]**2, variance, rtol=1e-9)
    sed = np.sum((np.asarray(cfg.photometry.fluxes) - pred)**2 / variance)
    for jitter in (0.2, 4.0):
        tr = _trace(context, {**latents, "frac_jitter_std": np.array(jitter)})
        model = np.asarray(tr["pred_spectrum_fluxes"]["value"])
        sigma = np.asarray(tr["spectrum_sigma_tot"]["value"])
        mask = np.asarray(context.spec_mask)
        assert mask.sum() == 40
        spec = np.sum(((np.asarray(context.spec_fluxes)[mask] - model[mask]) / sigma[mask])**2)
        for prefix, value, count in (("sed", sed, 3), ("spectroscopy", spec, 40), ("joint", sed + spec, 43)):
            assert _v(tr, prefix + "_chi2") == pytest.approx(value)
            assert _v(tr, prefix + "_n_eff") == count
            assert _v(tr, prefix + "_reduced_chi2") == pytest.approx(value / count)
        if jitter == 0.2:
            baseline = spec
        else:
            assert spec < baseline
