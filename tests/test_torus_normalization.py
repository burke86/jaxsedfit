"""The torus normalization must not depend on the wavelength grid.

``_torus_component`` normalizes the dust profile at ``GRAHSP_TORUS_NORM_A`` (12 micron). The
spectral-pixel continuum evaluates the torus on the rest wavelengths of the spectrum pixels,
which stop in the optical, so the normalization has to be taken at 12 micron itself and not at
a point of the grid.
"""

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
from jaxsedfit.model.agn import _torus_component
from jaxsedfit.model.constants import (
    GRAHSP_SI_ABS_LAM_A,
    GRAHSP_SI_ABS_WIDTH_A,
    GRAHSP_SI_EM_LAM_A,
    GRAHSP_SI_EM_WIDTH_A,
    GRAHSP_TORUS_NORM_A,
)
from jaxsedfit.model.joint_spectrum import _flambda_to_mjy
from jaxsedfit.model.sed import grahsp_photometric_model

jax.config.update("jax_enable_x64", True)


REDSHIFT = 0.3
WAVE_FULL = np.geomspace(3600.0, 10300.0, 600)  # observed-frame optical spectrum
CUTS = (9000.0, 10000.0)  # alternative red ends of the same spectrum
COMPONENTS = ("spec_disk_model_fluxes", "spec_host_model_fluxes", "spec_torus_model_fluxes")
TORUS_ARGS = (0.4, 0.3, 17.0, 0.45, 2.5, 0.35, 1.5)  # fcov, si, cool_lam, cool_width, hot_lam, hot_width, hot_fcov
SI_ARGS = (0.29, GRAHSP_SI_EM_LAM_A, GRAHSP_SI_ABS_LAM_A, GRAHSP_SI_EM_WIDTH_A, GRAHSP_SI_ABS_WIDTH_A)
L_AGN = 1.0e38


def _torus(wave):
    return np.asarray(_torus_component(wave, *TORUS_ARGS, *SI_ARGS, L_AGN))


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


def _cfg(wave_max):
    wave = WAVE_FULL[WAVE_FULL <= wave_max]
    agn = AGNConfig(
        fit_lines=False,
        use_smart_line_priors=False,
        feii_template=FeIITemplate(name="fe", wave=[1000.0, 2000.0, 3000.0], lumin=[0.0, 1.0, 0.0], wavelength_unit="angstrom"),
        emission_line_template=EmissionLineTemplate(
            wave=[486.1, 656.3], lumin_blagn=[1.0, 0.5], lumin_sy2=[0.2, 0.1], lumin_liner=[0.1, 0.05],
            wavelength_unit="angstrom",
        ),
    )
    return FitConfig(
        observation=Observation(object_id="torus-grid", redshift=REDSHIFT),
        photometry=PhotometryData(filter_names=["f1"], fluxes=[1.0], errors=[0.1]),
        filters=FilterSet(curves=[FilterCurve(name="f1", wave=[4000.0, 5000.0, 6000.0], transmission=[0.0, 1.0, 0.0])]),
        galaxy=GalaxyConfig(
            fit_host=True, dsps_ssp_fn="fake.h5", rest_wave_min=100.0, rest_wave_max=3.0e6, n_wave=1024,
            sfh_n_steps=16, use_energy_balance=True, dust_alpha=2.0,
        ),
        agn=agn,
        likelihood=LikelihoodConfig(variability_uncertainty=False, use_host_capture_model=False),
        spectroscopy=SpectroscopyData(wave_obs=wave, fluxes=np.ones_like(wave), errors=np.full_like(wave, 0.1)),
        nebular=NebularConfig(enabled=True, f_esc=0.0, f_dust=0.2, zgas=0.02, lines_width=300.0),
        inference=InferenceConfig(map_steps=2),
        prior_config=PriorConfig(stellar_mass=dist.Normal(8.0, 1.0e-6)),
    )


def _trace(cfg, data):
    context = build_model_context(cfg)
    assert context.spec_host_basis_jax is not None  # the spectral-pixel continuum branch
    model = substitute(lambda: grahsp_photometric_model(context, include_components=True), data=data)
    return context, trace(seed(model, 0)).get_trace()


def _latent(tr):
    return {k: np.asarray(v["value"]) for k, v in tr.items() if v["type"] == "sample" and not v.get("is_observed", False)}


# _torus_component on its own.


def test_torus_component_does_not_depend_on_grid_end():
    full = np.geomspace(1000.0, 3.0e5, 4000)
    for cut in (7000.0, 9000.0, 25000.0):
        short = full[full <= cut]
        np.testing.assert_allclose(_torus(short), _torus(full)[: short.size], rtol=1e-12)


def test_torus_component_is_normalized_at_12_micron():
    # Without the silicate term, lambda L_lambda(12 micron) = 2.5 fcov L_AGN. A grid that stops in
    # the optical must give the same torus as that grid with 12 micron appended.
    fcov, _, cool_lam, cool_width, hot_lam, hot_width, hot_fcov = TORUS_ARGS

    def no_si(wave):
        return np.asarray(
            _torus_component(wave, fcov, 0.0, cool_lam, cool_width, hot_lam, hot_width, hot_fcov, *SI_ARGS, L_AGN)
        )

    optical = np.geomspace(3000.0, 9000.0, 20)
    with_ref = no_si(np.append(optical, GRAHSP_TORUS_NORM_A))
    np.testing.assert_allclose(GRAHSP_TORUS_NORM_A * with_ref[-1], 2.5 * fcov * L_AGN, rtol=1e-12)
    np.testing.assert_allclose(no_si(optical), with_ref[:-1], rtol=1e-12)


def test_torus_component_unchanged_on_grids_that_contain_12_micron():
    # The previous normalization, at the grid point nearest 12 micron, is the same when that
    # point is 12 micron.
    fcov, si, cool_lam, cool_width, hot_lam, hot_width, hot_fcov = TORUS_ARGS
    wave = np.concatenate([np.geomspace(100.0, 1.0e5, 600), [GRAHSP_TORUS_NORM_A], np.geomspace(1.3e5, 3.0e6, 200)])
    log_wave_um = np.log10(wave / 1.0e4)
    profile = np.exp(-((log_wave_um - np.log10(cool_lam)) / cool_width) ** 2) + hot_fcov * cool_lam / hot_lam * np.exp(
        -((log_wave_um - np.log10(hot_lam)) / hot_width) ** 2
    )
    nearest = profile[np.argmin(np.abs(wave - GRAHSP_TORUS_NORM_A))]
    si_profile = np.exp(-0.5 * ((wave - SI_ARGS[1]) / SI_ARGS[3]) ** 2) - SI_ARGS[0] * np.exp(-0.5 * ((wave - SI_ARGS[2]) / SI_ARGS[4]) ** 2)
    previous = 2.5 * L_AGN * fcov / GRAHSP_TORUS_NORM_A * profile / nearest * (1.0 + (1.0 - 1.0e-6) * np.tanh(si) * si_profile)
    np.testing.assert_allclose(_torus(wave), previous, rtol=1e-12)


def test_torus_component_is_traceable_on_spectral_grids():
    wave = np.geomspace(3000.0, 9000.0, 50)
    jitted = jax.jit(lambda w: _torus_component(w, *TORUS_ARGS, *SI_ARGS, L_AGN))
    np.testing.assert_allclose(np.asarray(jitted(wave)), _torus(wave), rtol=1e-12)


# The spectral-pixel continuum of the full model.


def test_spectral_continuum_does_not_depend_on_spectrum_red_end(fake_ssp):
    _, full = _trace(_cfg(WAVE_FULL.max()), {"log_ebv_gal": np.log(0.2)})
    draw = _latent(full)
    for cut in CUTS:
        _, short = _trace(_cfg(cut), draw)
        n = int(np.sum(WAVE_FULL <= cut))
        for site in COMPONENTS:
            np.testing.assert_allclose(
                np.asarray(short[site]["value"]), np.asarray(full[site]["value"])[:n], rtol=1e-10, err_msg=f"{site} cut={cut}"
            )


def test_spectral_torus_matches_photometric_torus(fake_ssp):
    # A negligible host screen: the photometric torus is behind the host screen and the
    # spectral-pixel torus is not, a separate difference that this test does not cover.
    context, tr = _trace(_cfg(WAVE_FULL.max()), {"log_ebv_gal": np.log(1.0e-9)})
    spec_wave = np.asarray(context.spec_wave_obs)
    sed_on_pixels = np.asarray(
        _flambda_to_mjy(spec_wave, np.interp(spec_wave, np.asarray(context.obs_wave), np.asarray(tr["torus_obs_sed"]["value"])))
    )
    spec = np.asarray(tr["spec_torus_model_fluxes"]["value"])
    assert np.all(spec > 0.0)
    # Same model on two grids; what is left is the interpolation of the coarser SED grid.
    np.testing.assert_allclose(spec, sed_on_pixels, rtol=2e-3)
