"""Compact narrow-line aperture capture and constant-flux accounting."""

import jax
import numpy as np
import numpyro.distributions as dist
import pytest
from numpyro.handlers import seed, substitute, trace

from jaxsedfit.config import (
    AGNConfig,
    EmissionLineTemplate,
    FeIITemplate,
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
from jaxsedfit.context.build import build_model_context
from jaxsedfit.model.sed import grahsp_photometric_model

jax.config.update("jax_enable_x64", True)

REDSHIFT = 0.3
METHODS = ["psf", "psf", "psf", "aperture", "model"]
PSF_FWHM = [1.5, 1.3, 1.2, 1.3, 1.3]
APERTURE = [np.nan, np.nan, np.nan, 3.0, np.nan]
# Observed-frame bands at z 0.3: H-beta + [O III], H-alpha, a band without strong lines, then the first band again as
# an aperture band and as a total-flux band.
BAND_EDGES = [(6100.0, 6700.0), (8300.0, 8800.0), (4500.0, 5500.0), (6100.0, 6700.0), (6100.0, 6700.0)]
PSF_BANDS = np.array([True, True, True, False, False])


@pytest.fixture
def fake_ssp(monkeypatch):
    class _SSPData:
        ssp_lgmet = np.array([-2.0, -1.0, -0.3, 0.0])
        ssp_lg_age_gyr = np.array([-3.0, -2.0, -1.0, 0.0])
        ssp_wave = np.array([100.0, 500.0, 900.0, 2000.0, 5000.0, 10000.0, 30000.0])
        ssp_flux = np.full((4, 4, 7), 1.0e-16)

    monkeypatch.setattr("jaxsedfit.context.ssp._load_ssp_templates", lambda fn: _SSPData())
    monkeypatch.setattr("jaxsedfit.context.ssp._SSP_DATA_CACHE", {})
    monkeypatch.setattr("jaxsedfit.context.ssp._HOST_BASIS_CACHE", {})


def _cfg(fit_lines=False, flux_calibration=None):
    # Without spectral lines the native SED narrow lines are used; they enter the photometry only
    # without a spectrum, so that case has no spectrum.
    wave = np.geomspace(3800.0, 9000.0, 600)
    agn = AGNConfig(
        fit_lines=fit_lines,
        use_smart_line_priors=False,
        line_flux_scale_mjy=0.1,
        feii_template=FeIITemplate(name="fe", wave=[1000.0, 2000.0, 3000.0], lumin=[0.0, 1.0, 0.0], wavelength_unit="angstrom"),
        emission_line_template=EmissionLineTemplate(
            wave=[486.1, 500.7, 656.3], lumin_blagn=[1.0, 0.0, 0.5], lumin_sy2=[0.2, 1.0, 0.1],
            lumin_liner=[0.1, 0.3, 0.05], wavelength_unit="nm",
        ),
    )
    names = [f"f{i}" for i in range(len(METHODS))]
    spec_kwargs = {} if flux_calibration is None else {"flux_calibration": flux_calibration}
    return FitConfig(
        observation=Observation(object_id="narrow-line-spatial", redshift=REDSHIFT),
        photometry=PhotometryData(
            filter_names=names,
            fluxes=np.ones(len(names)),
            errors=np.full(len(names), 0.1),
            psf_fwhm_arcsec=PSF_FWHM,
            aperture_diameter_arcsec=APERTURE,
            photometry_method=METHODS,
        ),
        filters=FilterSet(
            curves=[
                FilterCurve(name=n, wave=[lo - 50.0, lo, hi, hi + 50.0], transmission=[0.0, 1.0, 1.0, 0.0])
                for n, (lo, hi) in zip(names, BAND_EDGES)
            ]
        ),
        galaxy=GalaxyConfig(
            fit_host=True, dsps_ssp_fn="fake.h5", rest_wave_min=100.0, rest_wave_max=3.0e6, n_wave=512,
            sfh_n_steps=16, use_energy_balance=True, dust_alpha=2.0,
        ),
        agn=agn,
        likelihood=LikelihoodConfig(variability_uncertainty=False, use_host_capture_model=True),
        spectroscopy=SpectroscopyData(
            wave_obs=wave, fluxes=np.ones_like(wave), errors=np.full_like(wave, 0.1),
            aperture_diameter_arcsec=2.0, psf_fwhm_arcsec=1.4, **spec_kwargs,
        ) if fit_lines else None,
        nebular=NebularConfig(enabled=True, f_esc=0.0, f_dust=0.2, zgas=0.02, lines_width=300.0),
        inference=InferenceConfig(map_steps=2),
        prior_config=PriorConfig(stellar_mass=dist.Normal(8.0, 1.0e-6)),
    )


def _trace(cfg, data):
    context = build_model_context(cfg)
    model = substitute(lambda: grahsp_photometric_model(context, include_components=True), data=data)
    return trace(seed(model, 0)).get_trace()


def _latent(tr):
    return {k: np.asarray(v["value"]) for k, v in tr.items() if v["type"] == "sample" and not v.get("is_observed", False)}


def _value(tr, site):
    return np.asarray(tr[site]["value"])


def _log_factor(tr, site):
    return float(tr[site]["fn"].log_factor)


@pytest.mark.parametrize("fit_lines", [False, True])
@pytest.mark.parametrize("host_scale", [0.4, 2.0])
def test_narrow_lines_follow_nucleus_and_remain_constant(fake_ssp, fit_lines, host_scale):
    fixed = {"log_host_capture_scale_arcsec": np.log(host_scale), "log_ebv_gal": np.log(0.1)}
    model = _cfg(fit_lines=fit_lines)
    base = _trace(model, fixed)
    draw = {**_latent(base), **fixed}
    point = _trace(model, draw)
    cap = _value(point, "host_capture_fraction_fluxes")
    assert np.all(cap[PSF_BANDS] < 1.0) and cap[4] == 1.0
    narrow = _value(point, "constant_agn_fluxes")
    assert np.all(narrow[:2] > 0.0)
    np.testing.assert_allclose(
        _value(point, "host_fluxes"), cap * _value(point, "host_total_fluxes"), rtol=1e-12,
    )
    np.testing.assert_allclose(
        _value(point, "variable_agn_fluxes") + narrow, _value(point, "agn_fluxes"), rtol=1e-12,
    )
    np.testing.assert_allclose(
        _value(point, "captured_agn_narrow_line_fluxes"),
        _value(point, "agn_narrow_line_fluxes_total"), rtol=1e-12,
    )
    if not fit_lines:
        np.testing.assert_allclose(narrow, _value(point, "agn_narrow_line_fluxes_total"), rtol=1e-12)
    else:
        narrow_spectrum = _value(point, "spectral_line_model_narrow")
        assert np.max(narrow_spectrum) > 0.0
        np.testing.assert_allclose(_value(point, "spectral_line_model_narrow_aperture"), narrow_spectrum, rtol=1e-12)
    # In the no-capture model, native narrow flux remains in the constant AGN
    # component. Its flux cannot depend on the fitted host radius or capture.
    model.likelihood.use_host_capture_model = False
    no_capture = _trace(model, draw)
    np.testing.assert_allclose(_value(no_capture, "constant_agn_fluxes"), narrow, rtol=1e-12, atol=1e-30)


@pytest.mark.parametrize("fit_host", [True, False])
def test_point_like_uses_point_source_capture_for_aperture_calibrated_spectra(fake_ssp, fit_host):
    fixed = {"log_host_capture_scale_arcsec": np.log(1.0), "log_ebv_gal": np.log(0.1)}
    cfg = _cfg(fit_lines=True, flux_calibration="aperture")
    cfg.galaxy.fit_host = fit_host
    base = _trace(cfg, fixed)
    draw = {**_latent(base), **fixed}
    context = build_model_context(cfg)
    point_source = float(np.asarray(context.spec_agn_capture_fraction)[0])
    assert 0.0 < point_source < 1.0
    point = _trace(cfg, draw)
    intrinsic = _value(point, "spectral_line_model_narrow")
    assert np.max(intrinsic) > 0.0
    np.testing.assert_allclose(_value(point, "spectral_line_model_narrow_aperture"), point_source * intrinsic, rtol=1e-12, atol=1e-30)
