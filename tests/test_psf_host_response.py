"""Seeing-convolved Plummer host response for Gaussian PSF photometry.

Explicit physical aperture and total-flux metadata retain their own capture
laws, as do spectroscopic apertures.
"""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from numpyro.handlers import seed, substitute, trace
from scipy.integrate import quad
from scipy.special import exp1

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
from jaxsedfit.model.aperture import (
    _gaussian_psf_fit_capture_fraction,
    _host_capture_fraction,
    gaussian_psf_fit_response,
)
from jaxsedfit.model.sed import grahsp_photometric_model

jax.config.update("jax_enable_x64", True)

FWHM_TO_SIGMA = 1.0 / 2.354820045


def _reference_response(a):
    """Direct quadrature of int_0^inf exp(-a x) / (1 + x)**2 dx."""
    if a < 1.0:
        return quad(lambda x: np.exp(-a * x) / (1.0 + x) ** 2, 0.0, np.inf, epsabs=0.0, epsrel=1e-13, limit=1000)[0]
    return quad(lambda y: np.exp(-y) / (1.0 + y / a) ** 2, 0.0, np.inf, epsabs=0.0, epsrel=1e-13, limit=1000)[0] / a


def _reference_gradient(a):
    """dP/da = -(exp(a) E1(a) (1 + a) - 1), valid where scipy's E1 does not underflow."""
    return -(np.exp(a) * exp1(a) * (1.0 + a) - 1.0)


# Unit level: the response function.


def test_response_matches_exponential_integral_and_quadrature():
    a = np.logspace(-6.0, 4.0, 301)
    got = np.asarray(gaussian_psf_fit_response(jnp.asarray(a)))
    quadrature = np.array([_reference_response(x) for x in a])
    np.testing.assert_allclose(got, quadrature, rtol=1e-10, atol=1e-12)
    small = a < 300.0
    closed = 1.0 - a[small] * np.exp(a[small]) * exp1(a[small])
    np.testing.assert_allclose(got[small], closed, rtol=1e-10, atol=1e-12)


def test_response_limits():
    assert float(gaussian_psf_fit_response(1.0e-12)) == pytest.approx(1.0, abs=1e-10)
    for a in (1.0e3, 1.0e4, 1.0e6):
        assert float(gaussian_psf_fit_response(a)) == pytest.approx(1.0 / a - 2.0 / a**2, rel=10.0 / a**2)


def test_response_gradient_matches_closed_form_and_stays_finite():
    a = np.logspace(-6.0, 2.0, 201)
    a = np.concatenate([a, [1.0]])  # the branch boundary
    grad = np.asarray(jax.vmap(jax.grad(gaussian_psf_fit_response))(jnp.asarray(a)))
    np.testing.assert_allclose(grad, _reference_gradient(a), rtol=1e-9)
    extremes = jnp.asarray([0.0, 1.0e-40, 1.0e-12, 1.0e12, 1.0e30])
    values = np.asarray(gaussian_psf_fit_response(extremes))
    grads = np.asarray(jax.vmap(jax.grad(gaussian_psf_fit_response))(extremes))
    assert np.all(np.isfinite(values)) and np.all(np.isfinite(grads))
    assert np.all((values >= 0.0) & (values <= 1.0))


def test_response_float32():
    a = np.logspace(-6.0, 4.0, 201)
    got = gaussian_psf_fit_response(jnp.asarray(a, dtype=jnp.float32))
    assert got.dtype == jnp.float32
    quadrature = np.array([_reference_response(x) for x in a])
    np.testing.assert_allclose(np.asarray(got, dtype=float), quadrature, atol=1e-6)
    grads = jax.vmap(jax.grad(gaussian_psf_fit_response))(jnp.asarray([1.0e-6, 0.5, 1.0, 2.0, 1.0e4], dtype=jnp.float32))
    assert np.all(np.isfinite(np.asarray(grads)))


def test_circular_and_gaussian_fit_responses_cross_at_0p432_fwhm():
    fwhm = 1.0
    sigma = fwhm * FWHM_TO_SIGMA
    r_eff = np.sqrt(2.0) * sigma

    def diff(ratio):
        host = ratio * fwhm
        return float(_gaussian_psf_fit_capture_fraction(r_eff, host)) - float(_host_capture_fraction(r_eff, host))

    assert float(_host_capture_fraction(r_eff, 0.432)) == pytest.approx(0.659, abs=1e-3)
    assert float(_gaussian_psf_fit_capture_fraction(r_eff, 0.432)) == pytest.approx(0.659, abs=1e-3)
    # Compact hosts: the circular aperture overestimates the recovered host flux; extended hosts: underestimates.
    assert diff(0.30) < 0.0 and diff(0.42) < 0.0
    assert diff(0.44) > 0.0 and diff(1.5) > 0.0
    assert abs(diff(0.4322)) < 1e-4


def test_gaussian_capture_fraction_uses_psf_sigma_and_keeps_invalid_radius_convention():
    fwhm = np.array([1.53, 1.44, 1.32, 1.26, 1.29])
    sigma = fwhm * FWHM_TO_SIGMA
    host = 0.8
    got = np.asarray(_gaussian_psf_fit_capture_fraction(np.sqrt(2.0) * sigma, host))
    expected = [_reference_response(host**2 / (4.0 * s**2)) for s in sigma]
    np.testing.assert_allclose(got, expected, rtol=1e-10)
    assert float(_gaussian_psf_fit_capture_fraction(np.nan, host)) == 1.0
    assert float(_gaussian_psf_fit_capture_fraction(0.0, host)) == 1.0


# Model level.

METHODS = ["psf", "psf", "aperture", "psf", "model"]
PSF_FWHM = [1.5, 1.3, 1.3, np.nan, 1.3]
APERTURE = [np.nan, np.nan, 3.0, np.nan, np.nan]
# Bands 0 and 1 are PSF bands; band 2 is an aperture band; band 3 is a PSF band
# without a FWHM (free capture fraction); band 4 is total flux.
PSF_BANDS = np.array([True, True, False, False, False])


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
    wave = np.geomspace(3800.0, 9000.0, 300)
    galaxy = GalaxyConfig(
        fit_host=True, dsps_ssp_fn="fake.h5", rest_wave_min=100.0, rest_wave_max=3.0e6, n_wave=512,
        sfh_n_steps=16, use_energy_balance=True, dust_alpha=2.0,
    )
    names = [f"f{i}" for i in range(len(METHODS))]
    return FitConfig(
        observation=Observation(object_id="psf-response", redshift=0.3),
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
                FilterCurve(name=n, wave=[3000.0 + 1000.0 * i, 4000.0 + 1000.0 * i, 5000.0 + 1000.0 * i], transmission=[0.0, 1.0, 0.0])
                for i, n in enumerate(names)
            ]
        ),
        galaxy=galaxy,
        agn=AGNConfig(
            fit_lines=False,
            use_smart_line_priors=False,
            feii_template=FeIITemplate(name="fe", wave=[1000.0, 2000.0, 3000.0], lumin=[0.0, 1.0, 0.0], wavelength_unit="angstrom"),
            emission_line_template=EmissionLineTemplate(
                wave=[486.1, 656.3], lumin_blagn=[1.0, 0.5], lumin_sy2=[0.2, 0.1], lumin_liner=[0.1, 0.05],
                wavelength_unit="angstrom",
            ),
        ),
        likelihood=LikelihoodConfig(variability_uncertainty=False, use_host_capture_model=True),
        spectroscopy=SpectroscopyData(
            wave_obs=wave, fluxes=np.ones_like(wave), errors=np.full_like(wave, 0.1),
            aperture_diameter_arcsec=2.0, psf_fwhm_arcsec=1.4,
        ),
        nebular=NebularConfig(enabled=True, f_esc=0.0, f_dust=0.2, zgas=0.02, lines_width=300.0),
        inference=InferenceConfig(map_steps=2),
        prior_config=PriorConfig(stellar_mass=dist.Normal(8.0, 1.0e-6)),
    )


def _trace(cfg, data):
    context = build_model_context(cfg)
    model = substitute(lambda: grahsp_photometric_model(context, include_components=True), data=data)
    return context, trace(seed(model, 0)).get_trace()


def _latent(tr):
    return {k: np.asarray(v["value"]) for k, v in tr.items() if v["type"] == "sample" and not v.get("is_observed", False)}


def _value(tr, site):
    return np.asarray(tr[site]["value"])


SITES = (
    "pred_fluxes",
    "host_fluxes",
    "variable_agn_fluxes",
    "constant_agn_fluxes",
    "host_capture_fraction_fluxes",
    "spectrum_host_capture_fraction",
    "log_host_capture_scale_arcsec_fit",
)


@pytest.mark.parametrize("host_scale", [0.3, 0.6, 2.0])
def test_psf_and_equal_radius_physical_aperture_have_correct_capture(fake_ssp, host_scale):
    fixed = {"log_host_capture_scale_arcsec": np.log(host_scale), "log_ebv_gal": np.log(0.1)}
    context, base = _trace(_cfg(), fixed)
    draw = {**_latent(base), **fixed}
    _, gauss = _trace(_cfg(), draw)
    aperture_cfg = _cfg()
    # Compare to real circular apertures of the same characteristic radius.
    sigma = np.asarray(PSF_FWHM) * FWHM_TO_SIGMA
    aperture_cfg.photometry.aperture_diameter_arcsec = [
        2 * np.sqrt(2.0) * sigma[i] if PSF_BANDS[i] else APERTURE[i]
        for i in range(len(METHODS))
    ]
    aperture_cfg.photometry.photometry_method = [
        "aperture" if PSF_BANDS[i] else METHODS[i] for i in range(len(METHODS))
    ]
    aperture_context, circular = _trace(aperture_cfg, draw)

    assert context.photometry_psf_scale.tolist() == PSF_BANDS.tolist()
    assert not np.any(aperture_context.photometry_psf_scale)
    for site in SITES:
        np.testing.assert_array_equal(_value(gauss, site), _value(base, site), err_msg=site)
    for site in ("photometry_loglike", "spectroscopy_loglike_factor"):
        assert float(gauss[site]["fn"].log_factor) == float(base[site]["fn"].log_factor), site
    assert float(gauss["spectroscopy_loglike_factor"]["fn"].log_factor) == float(circular["spectroscopy_loglike_factor"]["fn"].log_factor)
    assert float(gauss["photometry_loglike"]["fn"].log_factor) != float(circular["photometry_loglike"]["fn"].log_factor)

    cap_c = _value(circular, "host_capture_fraction_fluxes")
    cap_g = _value(gauss, "host_capture_fraction_fluxes")
    sigma = np.asarray(PSF_FWHM, dtype=float) * FWHM_TO_SIGMA
    np.testing.assert_allclose(cap_c[PSF_BANDS], 2.0 * sigma[PSF_BANDS] ** 2 / (2.0 * sigma[PSF_BANDS] ** 2 + host_scale**2), rtol=1e-12)
    expected_g = [_reference_response(host_scale**2 / (4.0 * s**2)) for s in sigma[PSF_BANDS]]
    np.testing.assert_allclose(cap_g[PSF_BANDS], expected_g, rtol=1e-9)
    # Non-PSF bands keep their capture fraction exactly.
    np.testing.assert_array_equal(cap_g[~PSF_BANDS], cap_c[~PSF_BANDS])
    # The spectroscopic aperture is untouched.
    np.testing.assert_array_equal(_value(gauss, "spectrum_host_capture_fraction"), _value(circular, "spectrum_host_capture_fraction"))
    np.testing.assert_array_equal(_value(gauss, "spec_host_model_fluxes"), _value(circular, "spec_host_model_fluxes"))

    # Predicted PSF flux = unresolved flux + capture * extended flux, consistently in every exported site.
    host_c, host_g = _value(circular, "host_fluxes"), _value(gauss, "host_fluxes")
    ratio = np.where(cap_c > 0.0, cap_g / cap_c, 1.0)
    np.testing.assert_allclose(host_g, host_c * ratio, rtol=1e-10, atol=1e-30)
    pred_c, pred_g = _value(circular, "pred_fluxes"), _value(gauss, "pred_fluxes")
    np.testing.assert_array_equal(pred_g[~PSF_BANDS], pred_c[~PSF_BANDS])
    assert np.all(np.abs(pred_g[PSF_BANDS] - pred_c[PSF_BANDS]) > 0.0)
    np.testing.assert_array_equal(_value(gauss, "variable_agn_fluxes"), _value(circular, "variable_agn_fluxes"))


def test_gaussian_fit_model_gradient_is_finite(fake_ssp):
    from numpyro.infer.util import log_density

    fixed = {"log_host_capture_scale_arcsec": np.log(0.5), "log_ebv_gal": np.log(0.1)}
    cfg = _cfg()
    context, tr = _trace(cfg, fixed)
    params = {**_latent(tr), **fixed}
    keys = sorted(params)

    def logp(log_scale):
        values = {k: jnp.asarray(params[k]) for k in keys}
        values["log_host_capture_scale_arcsec"] = log_scale
        return log_density(lambda: grahsp_photometric_model(context), (), {}, values)[0]

    for value in (np.log(0.05), np.log(0.5), np.log(5.0), np.log(50.0)):
        grad = float(jax.grad(logp)(jnp.asarray(value)))
        assert np.isfinite(grad)


def test_explicit_aperture_with_only_seeing_is_treated_as_aperture(fake_ssp):
    cfg = _cfg()
    cfg.photometry.photometry_method = ["fiber", "aperture", *METHODS[2:]]
    context = build_model_context(cfg)
    assert not np.any(context.photometry_psf_scale)


def test_batched_psf_metadata_is_not_taken_from_first_object(fake_ssp):
    from jaxsedfit.fitting.batched import BatchedContext
    from numpyro.infer.util import log_density

    psf_config = _cfg()
    aperture_config = _cfg()
    psf_config.spectroscopy = None
    aperture_config.spectroscopy = None
    aperture_config.photometry.photometry_method = ["aperture", "aperture", *METHODS[2:]]
    contexts = [build_model_context(cfg) for cfg in (psf_config, aperture_config)]
    assert np.any(contexts[0].photometry_psf_scale)
    assert not np.any(contexts[1].photometry_psf_scale)
    batched = BatchedContext(contexts)
    arrays, z = batched.stack(contexts)
    batched_model = batched.model()
    batch_lp = jax.jit(lambda p, a, zi: log_density(batched_model, (a, zi), {}, p)[0])
    for i, ctx in enumerate(contexts):
        model = lambda: grahsp_photometric_model(ctx, include_components=False)
        tr = trace(seed(model, 0)).get_trace()
        params = _latent(tr)
        expected = log_density(model, (), {}, params)[0]
        got = batch_lp(params, [a[i] for a in arrays], z[i])
        np.testing.assert_allclose(got, expected, rtol=1e-8, atol=1e-8)
