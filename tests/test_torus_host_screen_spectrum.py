"""The torus on the spectral pixels must see the host dust screen, as the torus on the SED grid does.

On the SED grid the torus is attenuated by the host screen (``torus_att_rest = torus_rest *
gal_att_factor``). The spectral-pixel continuum must apply the same screen to its torus, so that
the two branches describe the same model. The torus normalization is a single constant per
grid, so the tests compare shapes and attenuation ratios, which do not depend on it.
"""

import jax
import jax.numpy as jnp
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
from jaxsedfit.model.joint_spectrum import _flambda_to_mjy
from jaxsedfit.model.sed import grahsp_photometric_model

jax.config.update("jax_enable_x64", True)

REDSHIFT = 0.3
WAVE = np.geomspace(3600.0, 10300.0, 600)  # optical spectrum, observed frame
EBV_GAL = 0.3


@pytest.fixture
def fake_ssp(monkeypatch):
    class _SSPData:
        ssp_lgmet = np.array([-2.0, -1.0, -0.3, 0.0])
        ssp_lg_age_gyr = np.array([-3.0, -2.0, -1.0, 0.0])
        ssp_wave = np.array([100.0, 500.0, 900.0, 2000.0, 5000.0, 10000.0, 30000.0])
        ssp_flux = np.ones((4, 4, 7))

    monkeypatch.setattr("jaxsedfit.context.ssp._load_ssp_templates", lambda fn: _SSPData())
    monkeypatch.setattr("jaxsedfit.context.ssp._SSP_DATA_CACHE", {})
    monkeypatch.setattr("jaxsedfit.context.ssp._HOST_BASIS_CACHE", {})


def _cfg():
    agn = AGNConfig(
        fit_lines=False,
        use_smart_line_priors=False,
        feii_template=FeIITemplate(
            name="fe", wave=[1000.0, 2000.0, 3000.0], lumin=[0.0, 1.0, 0.0], wavelength_unit="angstrom"
        ),
        emission_line_template=EmissionLineTemplate(
            wave=[486.1, 656.3],
            lumin_blagn=[1.0, 0.5],
            lumin_sy2=[0.2, 0.1],
            lumin_liner=[0.1, 0.05],
            wavelength_unit="angstrom",
        ),
    )
    return FitConfig(
        observation=Observation(object_id="torus-host-screen", redshift=REDSHIFT),
        photometry=PhotometryData(filter_names=["f1"], fluxes=[1.0], errors=[0.1]),
        filters=FilterSet(
            curves=[FilterCurve(name="f1", wave=[4000.0, 5000.0, 6000.0], transmission=[0.0, 1.0, 0.0])]
        ),
        galaxy=GalaxyConfig(
            fit_host=True,
            dsps_ssp_fn="fake.h5",
            rest_wave_min=100.0,
            rest_wave_max=3.0e6,
            n_wave=1024,
            sfh_n_steps=16,
            use_energy_balance=True,
            dust_alpha=2.0,
        ),
        agn=agn,
        likelihood=LikelihoodConfig(variability_uncertainty=False, use_host_capture_model=False),
        spectroscopy=SpectroscopyData(wave_obs=WAVE, fluxes=np.ones_like(WAVE), errors=np.full_like(WAVE, 0.1)),
        nebular=NebularConfig(enabled=True, f_esc=0.0, f_dust=0.2, zgas=0.02, lines_width=300.0),
        inference=InferenceConfig(map_steps=2),
        prior_config=PriorConfig(stellar_mass=dist.Normal(8.0, 1.0e-6)),
    )


def _model(context, data):
    return substitute(lambda: grahsp_photometric_model(context, include_components=True), data=data)


def _traces(ebv_values):
    """Trace the model at several host E(B-V), all other parameters fixed to one prior draw."""
    context = build_model_context(_cfg())
    assert context.spec_host_basis_jax is not None  # the spectral-pixel continuum branch
    first = trace(seed(_model(context, {"log_ebv_gal": np.log(EBV_GAL), "log_ebv_agn": np.log(0.05)}), 0)).get_trace()
    draw = {
        k: np.asarray(v["value"])
        for k, v in first.items()
        if v["type"] == "sample" and not v.get("is_observed", False)
    }
    out = []
    for ebv in ebv_values:
        data = {**draw, "log_ebv_gal": np.log(ebv) if ebv > 0 else -np.inf}
        out.append(trace(seed(_model(context, data), 0)).get_trace())
    return context, draw, out


def _torus(tr, context):
    """Spectral torus and SED-grid torus on the same spectral pixels, in mJy."""
    spec_wave = np.asarray(context.spec_wave_obs)
    sed = np.interp(spec_wave, np.asarray(context.obs_wave), np.asarray(tr["torus_obs_sed"]["value"]))
    return np.asarray(tr["spec_torus_model_fluxes"]["value"]), np.asarray(_flambda_to_mjy(spec_wave, sed))


def test_spectral_torus_attenuation_matches_sed_grid(fake_ssp):
    context, _, (dusty, clear) = _traces([EBV_GAL, 0.0])
    np.testing.assert_allclose(dusty["spec_disk_model_fluxes"]["value"], clear["spec_disk_model_fluxes"]["value"])
    spec_dusty, sed_dusty = _torus(dusty, context)
    spec_clear, sed_clear = _torus(clear, context)
    spec_ratio = spec_dusty / spec_clear
    assert np.all(spec_ratio < 1.0)
    np.testing.assert_allclose(spec_ratio, sed_dusty / sed_clear, rtol=1e-3)


def test_spectral_torus_shape_matches_sed_grid(fake_ssp):
    context, _, traces = _traces([0.1, EBV_GAL, 1.0])
    for ebv, tr in zip([0.1, EBV_GAL, 1.0], traces):
        spec, sed = _torus(tr, context)
        assert np.all(spec > 0.0)
        ratio = spec / sed  # one constant: only the normalization of the torus template may differ
        np.testing.assert_allclose(ratio, np.median(ratio), rtol=2e-3, err_msg=f"ebv_gal={ebv}")


def test_zero_host_screen_leaves_spectrum_unattenuated(fake_ssp):
    context, _, (tiny, zero) = _traces([1.0e-12, 0.0])
    for site in ("spec_torus_model_fluxes", "spec_disk_model_fluxes", "spec_host_model_fluxes"):
        np.testing.assert_allclose(
            np.asarray(tiny[site]["value"]), np.asarray(zero[site]["value"]), rtol=1e-9, err_msg=site
        )
    spec, sed = _torus(zero, context)
    ratio = spec / sed
    np.testing.assert_allclose(ratio, np.median(ratio), rtol=2e-3)


def test_spectral_torus_gradient_in_host_ebv_is_finite_and_negative(fake_ssp):
    context, draw, _ = _traces([])

    def total_torus(log_ebv):
        tr = trace(seed(_model(context, {**draw, "log_ebv_gal": log_ebv}), 0)).get_trace()
        return jnp.sum(tr["spec_torus_model_fluxes"]["value"])

    grad = float(jax.grad(total_torus)(jnp.log(EBV_GAL)))
    assert np.isfinite(grad)
    assert grad < 0.0  # more host dust, less torus light in the spectrum
