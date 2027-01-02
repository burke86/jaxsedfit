import numpy as np
import jax
import jax.numpy as jnp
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
from jaxsedfit.fitting.core import JAXSEDFit
from jaxsedfit.model.constants import GRAHSP_PL_BEND_LOC_A, GRAHSP_PL_BEND_WIDTH, GRAHSP_PL_CUTOFF_A
from jaxsedfit.model.photometry import (
    _project_filters,
    _project_fixed_cached_local_line_filters,
    _project_fixed_cached_local_nebular_line_filters,
    _project_local_line_filters,
    _project_integrated_local_line_filters,
    _redshift_to_obs,
)
from jaxsedfit.model.sed import evaluate_photometric_state, grahsp_photometric_model
from jaxsedfit.context.build import build_model_context


def _patch_ssp(monkeypatch):
    class _SSPData:
        ssp_lgmet = np.array([-2.0, -1.0, -0.3, 0.0])
        ssp_lg_age_gyr = np.array([-3.0, -2.0, -1.0, 0.0])
        ssp_wave = np.array([100.0, 500.0, 900.0, 2000.0, 5000.0, 10000.0])
        ssp_flux = np.ones((4, 4, 6))

    monkeypatch.setattr("jaxsedfit.context.ssp._load_ssp_templates", lambda fn: _SSPData())
    monkeypatch.setattr("jaxsedfit.context.ssp._SSP_DATA_CACHE", {})
    monkeypatch.setattr("jaxsedfit.context.ssp._HOST_BASIS_CACHE", {})


def _cfg(
    *,
    fit_host=True,
    fit_agn=True,
    fit_host_kinematics=False,
    fit_feii_broadening=False,
    fit_balmer_continuum=False,
    rest_wave_max=3.0e6,
    n_wave=512,
    spectroscopy_enabled=False,
    aperture_diameter_arcsec=None,
):
    return FitConfig(
        observation=Observation(object_id="assembly", redshift=0.05),
        photometry=PhotometryData(
            filter_names=["f1"],
            fluxes=[1.0],
            errors=[0.1],
            aperture_diameter_arcsec=aperture_diameter_arcsec,
        ),
        filters=FilterSet(
            curves=[FilterCurve(name="f1", wave=[1500.0, 2000.0, 2500.0], transmission=[0.0, 1.0, 0.0])],
        ),
        galaxy=GalaxyConfig(
            fit_host=fit_host,
            dsps_ssp_fn="fake-assembly.h5",
            fit_host_kinematics=fit_host_kinematics,
            rest_wave_min=100.0,
            rest_wave_max=rest_wave_max,
            n_wave=n_wave,
            sfh_n_steps=16,
            use_energy_balance=True,
            dust_alpha=2.0,
        ),
        agn=AGNConfig(
            fit_agn=fit_agn,
            fit_feii_broadening=fit_feii_broadening,
            fit_balmer_continuum=fit_balmer_continuum,
            feii_template=FeIITemplate(name="fe", wave=[1000.0, 2000.0, 3000.0], lumin=[0.0, 1.0, 0.0], wavelength_unit="angstrom"),
            emission_line_template=EmissionLineTemplate(
                wave=[486.1, 656.3],
                lumin_blagn=[1.0, 0.5],
                lumin_sy2=[0.2, 0.1],
                lumin_liner=[0.1, 0.05],
                wavelength_unit="angstrom",
            ),
        ),
        likelihood=LikelihoodConfig(
            variability_uncertainty=False,
            use_host_capture_model=False,
        ),
        spectroscopy=(
            SpectroscopyData(
                wave_obs=[1200.0, 1500.0, 1800.0],
                fluxes=[1.0, 1.0, 1.0],
                errors=[0.1, 0.1, 0.1],
            )
            if spectroscopy_enabled
            else None
        ),
        nebular=NebularConfig(enabled=True, f_esc=0.0, f_dust=0.2, zgas=0.02, lines_width=300.0),
        inference=InferenceConfig(map_steps=2),
        prior_config=PriorConfig(stellar_mass=dist.Normal(8.0, 1.0e-6)),
    )


def _deterministic_trace(context, data=None):
    data = {} if data is None else data
    model = substitute(lambda: grahsp_photometric_model(context, include_components=True), data=data)
    return trace(seed(model, 0)).get_trace()


def test_spectrum_only_context_and_likelihood(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _cfg(spectroscopy_enabled=True, fit_host=False, n_wave=256)
    cfg.photometry = None
    cfg.filters = FilterSet()
    cfg.agn.fit_lines = False
    cfg.agn.use_smart_line_priors = False
    context = build_model_context(cfg)

    assert context.fluxes.size == 0
    assert context.filters == []
    assert context.spec_wave_obs.size == 3
    tr = _deterministic_trace(context, _fixed_component_data())
    assert "spectroscopy_loglike_factor" in tr
    assert "photometry_obs" not in tr


def test_joint_spectrum_likelihood_fits_the_jaxqsofit_jitter(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _cfg(spectroscopy_enabled=True, fit_host=False, n_wave=256)
    cfg.photometry = None
    cfg.filters = FilterSet()
    cfg.agn.fit_lines = False
    cfg.agn.use_smart_line_priors = False
    context = build_model_context(cfg)
    tr = _deterministic_trace(context, {**_fixed_component_data(), "frac_jitter": 0.3})

    assert isinstance(tr["frac_jitter"]["fn"], dist.HalfNormal)
    assert float(tr["frac_jitter"]["fn"].scale) == pytest.approx(0.02)
    model = np.asarray(tr["pred_spectrum_fluxes"]["value"])
    sigma = np.sqrt(0.1**2 + (0.3 * model) ** 2)
    np.testing.assert_allclose(tr["spectrum_sigma_tot"]["value"], sigma)
    expected = dist.StudentT(cfg.likelihood.spectrum_student_t_df, model, sigma).log_prob(np.ones(3)).sum()
    assert float(tr["spectroscopy_loglike_factor"]["fn"].log_factor) == pytest.approx(float(expected))


def test_fit_config_requires_at_least_one_dataset():
    cfg = FitConfig(observation=Observation(redshift=0.1))
    with pytest.raises(ValueError, match="photometry, spectroscopy, or both"):
        cfg.validate()


def test_spectroscopy_validates_resolving_power():
    spectrum = SpectroscopyData(wave_obs=[5000.0], fluxes=[1.0], errors=[0.1], resolving_power=0.0)
    with pytest.raises(ValueError, match="resolving_power"):
        spectrum.validate()


def _deterministic_likelihood_trace(context, data=None):
    data = {} if data is None else data
    model = substitute(lambda: grahsp_photometric_model(context, include_components=False), data=data)
    return trace(seed(model, 0)).get_trace()


def _site(tr, key):
    return np.asarray(tr[key]["value"], dtype=float)


def _log_positive(value):
    return np.array(np.log(max(float(value), 1.0e-12)))


def _weighted_std(x, weight):
    weight = np.clip(np.asarray(weight, dtype=float), 0.0, None)
    mean = np.sum(x * weight) / np.maximum(np.sum(weight), 1.0e-300)
    var = np.sum(weight * (x - mean) ** 2) / np.maximum(np.sum(weight), 1.0e-300)
    return np.sqrt(var)


def _fixed_component_data():
    return {
        "log_ebv_gal": _log_positive(0.2),
        "log_ebv_agn": _log_positive(0.1),
        "dust_alpha": np.array(2.0),
        "log_agn_amp": np.array(np.log(1.0e34)),
        "uv_slope": np.array(0.0),
        "pl_slope": np.array(-1.0),
        "pl_bend_loc": np.array(GRAHSP_PL_BEND_LOC_A),
        "pl_bend_width": np.array(GRAHSP_PL_BEND_WIDTH),
        "pl_cutoff": np.array(GRAHSP_PL_CUTOFF_A),
        "fcov": np.array(0.2),
        "si": np.array(0.0),
        "cool_lam": np.array(17.0),
        "cool_width": np.array(0.45),
        "hot_lam": np.array(2.0),
        "hot_width": np.array(0.5),
        "log_hot_fcov": _log_positive(0.1),
        "broad_lines_strength": np.array(1.0),
        "narrow_lines_strength": np.array(1.0),
        "log_broad_line_width_kms": np.array(np.log(3000.0)),
        "log_narrow_line_width_kms": np.array(np.log(500.0)),
        "feii_norm": np.array(1.0),
        "feii_fwhm": np.array(3000.0),
        "feii_shift": np.array(0.0),
        "balmer_norm": np.array(0.2),
        "balmer_tau": np.array(1.0),
        "balmer_vel": np.array(3000.0),
    }


def test_attenuation_uncertainty_uses_dimensionless_band_flux_ratio(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _cfg()
    cfg.likelihood.attenuation_model_uncertainty = True
    context = build_model_context(cfg)
    tr = _deterministic_trace(context, _fixed_component_data())

    transmitted = _site(tr, "transmitted_fraction_fluxes")
    assert np.all(np.isfinite(transmitted))
    assert np.all((transmitted >= 1.0e-4) & (transmitted <= 1.0))
    assert np.any(transmitted < 0.99)


def test_native_agn_lines_use_distinct_broad_and_narrow_widths(monkeypatch):
    _patch_ssp(monkeypatch)
    # Grid must cover the 1500-2500 A test filter; n_wave keeps ~4096 points per decade.
    cfg = _cfg(fit_host=False, n_wave=5800, rest_wave_max=2500.0)
    cfg.nebular.enabled = False
    cfg.agn.fit_balmer_continuum = False
    context = build_model_context(cfg)

    data = _fixed_component_data()
    data["log_broad_line_width_kms"] = np.array(np.log(3000.0))
    data["log_narrow_line_width_kms"] = np.array(np.log(300.0))
    data["feii_norm"] = np.array(0.0)
    tr = _deterministic_trace(context, data)

    wave = _site(tr, "rest_wave")
    near_hbeta = (wave > 470.0) & (wave < 505.0)
    broad_std = _weighted_std(wave[near_hbeta], _site(tr, "line_bl_rest_sed")[near_hbeta])
    narrow_std = _weighted_std(wave[near_hbeta], _site(tr, "line_nl_rest_sed")[near_hbeta])

    assert broad_std > 5.0 * narrow_std


def test_systematics_width_default_is_tight_log_prior(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _cfg()
    cfg.likelihood.fit_systematics_width = True
    context = build_model_context(cfg)

    tr = _deterministic_likelihood_trace(
        context,
        {
            **_fixed_component_data(),
            "log_systematics_width": _log_positive(0.10),
        },
    )

    assert "log_systematics_width" in tr
    assert "systematics_width" in tr
    assert tr["log_systematics_width"]["type"] == "sample"
    assert tr["systematics_width"]["type"] == "deterministic"
    fn = tr["log_systematics_width"]["fn"]
    assert fn.__class__.__name__ == "TwoSidedTruncatedDistribution"
    assert np.isclose(np.asarray(fn.base_dist.loc), np.log(0.10))
    assert np.isclose(np.asarray(fn.base_dist.scale), 0.05)
    assert np.isclose(np.asarray(fn.low), np.log(0.07))
    assert np.isclose(np.asarray(fn.high), np.log(0.15))
    assert np.isclose(_site(tr, "systematics_width"), 0.10)
    assert "photometry_loglike" in tr
    assert _site(tr, "sed_n_eff") == 1.0
    assert np.isnan(_site(tr, "spectroscopy_chi2"))
    assert _site(tr, "spectroscopy_n_eff") == 0.0
    assert np.isnan(_site(tr, "spectroscopy_reduced_chi2"))
    assert _site(tr, "joint_chi2") == pytest.approx(_site(tr, "sed_chi2"))
    assert _site(tr, "joint_n_eff") == pytest.approx(_site(tr, "sed_n_eff"))
    assert _site(tr, "joint_reduced_chi2") == pytest.approx(
        _site(tr, "sed_reduced_chi2")
    )


def test_systematics_width_can_be_sampled_with_exponential_prior(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _cfg()
    cfg.likelihood.fit_systematics_width = True
    cfg.prior_config.likelihood.systematics_width = dist.Exponential(20.0)
    context = build_model_context(cfg)

    tr = _deterministic_likelihood_trace(
        context,
        {
            **_fixed_component_data(),
            "systematics_width": np.array(0.02),
        },
    )

    assert "systematics_width" in tr
    assert tr["systematics_width"]["type"] == "sample"
    assert np.isclose(np.asarray(tr["systematics_width"]["fn"].rate), 20.0)
    assert np.isclose(_site(tr, "systematics_width"), 0.02)
    assert "photometry_loglike" in tr


def test_systematics_width_can_use_log_normal_override(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _cfg()
    cfg.likelihood.fit_systematics_width = True
    cfg.prior_config.likelihood.log_systematics_width = dist.Normal(np.log(0.02), 0.2)
    context = build_model_context(cfg)

    tr = _deterministic_likelihood_trace(
        context,
        {
            **_fixed_component_data(),
            "log_systematics_width": _log_positive(0.02),
        },
    )

    assert "log_systematics_width" in tr
    assert "systematics_width" in tr
    assert tr["log_systematics_width"]["type"] == "sample"
    assert tr["systematics_width"]["type"] == "deterministic"
    assert np.isclose(_site(tr, "systematics_width"), 0.02)


def test_systematics_width_can_use_physical_lognormal_prior(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _cfg()
    cfg.likelihood.fit_systematics_width = True
    cfg.prior_config.likelihood.systematics_width = dist.LogNormal(np.log(0.02), 0.2)
    context = build_model_context(cfg)

    tr = _deterministic_likelihood_trace(
        context,
        {
            **_fixed_component_data(),
            "systematics_width": np.array(0.02),
        },
    )

    assert "systematics_width" in tr
    assert tr["systematics_width"]["type"] == "sample"
    assert tr["systematics_width"]["fn"].__class__.__name__ == "LogNormal"
    assert np.isclose(_site(tr, "systematics_width"), 0.02)


def test_agn_systematics_width_prior_is_centered_on_twenty_percent(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _cfg()
    context = build_model_context(cfg)

    tr = _deterministic_likelihood_trace(
        context,
        {
            **_fixed_component_data(),
            "log_agn_systematics_width": np.array(np.log(0.1)),
        },
    )

    assert tr["log_agn_systematics_width"]["type"] == "sample"
    fn = tr["log_agn_systematics_width"]["fn"]
    assert fn.__class__.__name__ == "Normal"
    assert np.isclose(np.asarray(fn.loc), np.log(0.20))
    assert np.isclose(np.asarray(fn.scale), 0.5)
    assert np.isclose(_site(tr, "agn_systematics_width"), 0.1)


def test_positive_geometry_parameters_are_sampled_in_log_space(monkeypatch):
    _patch_ssp(monkeypatch)
    context = build_model_context(_cfg())

    tr = _deterministic_trace(context, _fixed_component_data())

    for log_key, value_key in (
        ("log_ebv_gal", "ebv_gal"),
        ("log_ebv_agn", "ebv_agn"),
        ("log_hot_fcov", "hot_fcov"),
    ):
        assert log_key in tr
        assert value_key in tr
        assert tr[log_key]["type"] == "sample"
        assert tr[value_key]["type"] == "deterministic"
        np.testing.assert_allclose(_site(tr, value_key), np.exp(_site(tr, log_key)))

    assert "log_gal_lgmet_scatter" not in tr
    assert _site(tr, "gal_lgmet_scatter_fit") == pytest.approx(0.0)


def test_default_stellar_and_nebular_metallicity_are_fixed_and_tied(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _cfg()
    context = build_model_context(cfg)
    tr = _deterministic_trace(context, _fixed_component_data())

    assert cfg.galaxy.tie_stellar_nebular_metallicity is True
    assert "gal_lgmet" not in tr
    assert "nebular_zgas" not in tr
    assert _site(tr, "nebular_zgas_fit") == pytest.approx(0.02)
    assert _site(tr, "gal_lgmet_fit") == pytest.approx(np.log10(0.02))
    assert _site(tr, "gal_lgmet_scatter_fit") == pytest.approx(0.0)


def test_sampled_nebular_metallicity_is_shared_with_host_when_tied(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _cfg()
    cfg.prior_config.nebular.zgas = dist.Normal(0.02, 0.005)
    context = build_model_context(cfg)
    data = {**_fixed_component_data(), "nebular_zgas": np.array(0.012)}
    tr = _deterministic_trace(context, data)

    assert tr["nebular_zgas"]["type"] == "sample"
    assert _site(tr, "nebular_zgas_fit") == pytest.approx(0.012)
    assert _site(tr, "gal_lgmet_fit") == pytest.approx(np.log10(0.012))


def test_sampled_tied_nebular_metallicity_has_finite_gradient(monkeypatch):
    # With zero metallicity scatter, the DSPS weights used to give a NaN gradient.
    _patch_ssp(monkeypatch)
    cfg = _cfg()
    cfg.prior_config.nebular.zgas = dist.Normal(0.02, 0.005)
    context = build_model_context(cfg)
    data = _fixed_component_data()

    def log_prob(zgas):
        model = substitute(lambda: grahsp_photometric_model(context), data={**data, "nebular_zgas": zgas})
        tr = trace(seed(model, 0)).get_trace()
        return sum(jnp.sum(site["fn"].log_prob(site["value"])) for site in tr.values() if site["type"] == "sample")

    grad = jax.grad(log_prob)(jnp.asarray(0.012))
    assert np.isfinite(grad)
    assert grad != 0.0


def test_sampled_stellar_metallicity_is_shared_with_nebular_when_tied(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _cfg()
    cfg.prior_config.host.gal_lgmet = dist.Normal(np.log10(0.019), 0.2)
    context = build_model_context(cfg)
    data = {**_fixed_component_data(), "gal_lgmet": np.array(np.log10(0.012))}
    tr = _deterministic_trace(context, data)

    assert tr["gal_lgmet"]["type"] == "sample"
    assert _site(tr, "gal_lgmet_fit") == pytest.approx(np.log10(0.012))
    assert _site(tr, "nebular_zgas_fit") == pytest.approx(0.012)


def test_untied_stellar_and_nebular_metallicity_can_differ(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _cfg()
    cfg.galaxy.tie_stellar_nebular_metallicity = False
    cfg.galaxy.stellar_metallicity = 0.019
    cfg.nebular.zgas = 0.02
    context = build_model_context(cfg)
    tr = _deterministic_trace(context, _fixed_component_data())

    assert _site(tr, "nebular_zgas_fit") == pytest.approx(0.02)
    assert _site(tr, "gal_lgmet_fit") == pytest.approx(np.log10(0.019))


@pytest.mark.parametrize("agn_type", [1, 2, 3])
def test_default_extinction_priors(monkeypatch, agn_type):
    from jaxsedfit.model.dustlaw import ExtendedLogEBV, LogHalfStudentT4

    _patch_ssp(monkeypatch)
    cfg = _cfg()
    cfg.agn.agn_type = agn_type
    tr = _deterministic_trace(build_model_context(cfg), _fixed_component_data())
    for key in ("log_ebv_gal", "log_ebv_agn"):
        prior = tr[key]["fn"]
        if agn_type == 1 and key == "log_ebv_agn":
            assert isinstance(prior, LogHalfStudentT4)
            assert prior.scale == 0.03
        else:
            assert isinstance(prior, ExtendedLogEBV)
        assert np.isfinite(prior.log_prob(np.log(0.001)))
        assert np.isneginf(prior.log_prob(np.log(11.0)))


@pytest.mark.parametrize("curve", ["grahsp", "noll2009"])
def test_type1_agn_has_one_screen_in_sed_and_local_line_projection(monkeypatch, curve):
    _patch_ssp(monkeypatch)
    cfg = _cfg(fit_balmer_continuum=True)
    cfg.galaxy.attenuation_curve = curve
    # Place both native lines inside the photometric band.
    cfg.agn.emission_line_template.wave = [1850.0, 2050.0]
    context = build_model_context(cfg)
    data = _fixed_component_data()
    baseline = _deterministic_trace(context, data)
    host = _deterministic_trace(context, {**data, "log_ebv_gal": np.log(0.5)})
    agn = _deterministic_trace(context, {**data, "log_ebv_agn": np.log(0.5)})
    for site in (
        "disk_rest_sed", "feii_rest_sed", "balmer_rest_sed", "line_rest_sed",
        "disk_fluxes", "line_bl_fluxes", "line_nl_fluxes", "agn_transmission_5100_fit",
        "log_agn_bol_luminosity_attenuated_fit",
    ):
        np.testing.assert_allclose(_site(baseline, site), _site(host, site), atol=0, err_msg=site)
        assert _site(agn, site).sum() < _site(baseline, site).sum(), site
    assert _site(host, "torus_rest_sed").sum() < _site(baseline, "torus_rest_sed").sum()


@pytest.mark.parametrize("agn_type", [2, 3])
def test_obscured_agn_still_sees_host_and_nuclear_dust(monkeypatch, agn_type):
    _patch_ssp(monkeypatch)
    cfg = _cfg()
    cfg.agn.agn_type = agn_type
    context = build_model_context(cfg)
    data = _fixed_component_data()
    baseline = _deterministic_trace(context, data)
    for name in ("log_ebv_gal", "log_ebv_agn"):
        dusty = _deterministic_trace(context, {**data, name: np.log(0.5)})
        assert _site(dusty, "agn_transmission_5100_fit") < _site(baseline, "agn_transmission_5100_fit")


@pytest.mark.parametrize("log_prior", [False, True])
def test_type1_reddening_prior_override(monkeypatch, log_prior):
    _patch_ssp(monkeypatch)
    cfg = _cfg()
    name = "log_ebv_agn" if log_prior else "ebv_agn"
    prior = dist.Normal(-2.0, 0.2) if log_prior else dist.LogNormal(-2.0, 0.2)
    setattr(cfg.prior_config.agn, name, prior)
    tr = _deterministic_trace(build_model_context(cfg))
    assert tr[name]["type"] == "sample"
    value = _site(tr, name)
    np.testing.assert_allclose(tr[name]["fn"].log_prob(value), prior.log_prob(value))
    np.testing.assert_allclose(_site(tr, "ebv_agn"), np.exp(value) if log_prior else value)


def test_default_torus_and_agn_feature_priors(monkeypatch):
    _patch_ssp(monkeypatch)
    context = build_model_context(_cfg())

    tr = _deterministic_trace(context, _fixed_component_data())

    linear_uniform_bounds = {
        "cool_lam": (10.0, 30.0),
        "cool_width": (0.2, 0.65),
        "hot_lam": (1.0, 5.5),
        "hot_width": (0.2, 0.65),
    }
    for key, (low, high) in linear_uniform_bounds.items():
        prior = tr[key]["fn"]
        assert prior.__class__.__name__ == "Uniform"
        np.testing.assert_allclose(np.asarray(prior.low), low)
        np.testing.assert_allclose(np.asarray(prior.high), high)

    si = tr["si"]["fn"]
    assert si.__class__.__name__ == "Normal"
    np.testing.assert_allclose(np.asarray(si.loc), 0.0)
    np.testing.assert_allclose(np.asarray(si.scale), 1.0)

    fcov = tr["fcov"]["fn"]
    assert fcov.__class__.__name__ == "Uniform"
    np.testing.assert_allclose(np.asarray(fcov.low), 0.05)
    np.testing.assert_allclose(np.asarray(fcov.high), 0.95)

    log_hot_fcov = tr["log_hot_fcov"]["fn"]
    np.testing.assert_allclose(np.asarray(log_hot_fcov.low), np.log(0.04))
    np.testing.assert_allclose(np.asarray(log_hot_fcov.high), np.log(10.0))

    for key, (low, high) in {
        "broad_lines_strength": (0.3, 20.0),
        "feii_norm": (0.63, 31.6),
    }.items():
        prior = tr[key]["fn"]
        assert prior.__class__.__name__ == "LogUniform"
        np.testing.assert_allclose(np.asarray(prior.low), low)
        np.testing.assert_allclose(np.asarray(prior.high), high)


def test_component_rest_and_observed_seds_sum_to_total(monkeypatch):
    _patch_ssp(monkeypatch)
    context = build_model_context(_cfg(fit_balmer_continuum=True))
    tr = _deterministic_trace(
        context,
        {
            "log_ebv_gal": _log_positive(0.2),
            "log_ebv_agn": _log_positive(0.1),
            "dust_alpha": np.array(2.0),
            "log_agn_amp": np.array(np.log(1.0e34)),
            "uv_slope": np.array(0.0),
            "pl_slope": np.array(-1.0),
            "pl_bend_loc": np.array(GRAHSP_PL_BEND_LOC_A),
            "pl_bend_width": np.array(GRAHSP_PL_BEND_WIDTH),
            "pl_cutoff": np.array(GRAHSP_PL_CUTOFF_A),
            "fcov": np.array(0.2),
            "si": np.array(0.0),
            "cool_lam": np.array(17.0),
            "cool_width": np.array(0.45),
            "hot_lam": np.array(2.0),
            "hot_width": np.array(0.5),
            "log_hot_fcov": _log_positive(0.1),
            "broad_lines_strength": np.array(1.0),
            "narrow_lines_strength": np.array(1.0),
            "log_broad_line_width_kms": np.array(np.log(3000.0)),
            "log_narrow_line_width_kms": np.array(np.log(500.0)),
            "feii_norm": np.array(1.0),
            "feii_fwhm": np.array(3000.0),
            "feii_shift": np.array(0.0),
            "balmer_norm": np.array(0.2),
            "balmer_tau": np.array(1.0),
            "balmer_vel": np.array(3000.0),
        },
    )

    agn_parts = _site(tr, "disk_rest_sed") + _site(tr, "torus_rest_sed") + _site(tr, "feii_rest_sed") + _site(tr, "line_rest_sed") + _site(tr, "balmer_rest_sed")
    host_parts = _site(tr, "host_rest_sed") + _site(tr, "nebular_rest_sed")
    total_parts = _site(tr, "host_total_rest_sed") + _site(tr, "dust_rest_sed") + _site(tr, "agn_rest_sed")

    assert np.allclose(_site(tr, "agn_rest_sed"), agn_parts, rtol=2.0e-10, atol=1.0e-20)
    assert np.allclose(_site(tr, "host_total_rest_sed"), host_parts, rtol=2.0e-10, atol=1.0e-20)
    assert np.allclose(_site(tr, "total_rest_sed"), total_parts, rtol=2.0e-10, atol=1.0e-20)

    agn_obs_parts = _site(tr, "disk_obs_sed") + _site(tr, "torus_obs_sed") + _site(tr, "feii_obs_sed") + _site(tr, "line_obs_sed") + _site(tr, "balmer_obs_sed")
    host_obs_parts = _site(tr, "host_obs_sed") + _site(tr, "nebular_obs_sed")
    total_obs_parts = _site(tr, "host_total_obs_sed") + _site(tr, "dust_obs_sed") + _site(tr, "agn_obs_sed")

    assert np.allclose(_site(tr, "agn_obs_sed"), agn_obs_parts, rtol=2.0e-10, atol=1.0e-40)
    assert np.allclose(_site(tr, "host_total_obs_sed"), host_obs_parts, rtol=2.0e-10, atol=1.0e-40)
    assert np.allclose(_site(tr, "total_obs_sed"), total_obs_parts, rtol=2.0e-10, atol=1.0e-40)


def test_native_balmer_amplitude_scales_with_grahsp_agn_5100_normalization(monkeypatch):
    _patch_ssp(monkeypatch)
    context = build_model_context(_cfg(fit_balmer_continuum=True))
    low_data = _fixed_component_data()
    high_data = _fixed_component_data()
    low_data["log_agn_amp"] = np.array(np.log(1.0e33))
    high_data["log_agn_amp"] = np.array(np.log(1.0e34))

    low = _site(_deterministic_trace(context, low_data), "balmer_rest_sed")
    high = _site(_deterministic_trace(context, high_data), "balmer_rest_sed")

    assert np.any(low > 0.0)
    # The shared Balmer model is rendered by FFT, which is linear to round-off
    # relative to its peak, so the far tails get an absolute tolerance.
    np.testing.assert_allclose(high, 10.0 * low, rtol=2.0e-10, atol=1.0e-12 * float(np.max(np.abs(high))))


def test_torus_component_gets_host_but_not_additional_agn_extinction(monkeypatch):
    _patch_ssp(monkeypatch)
    context = build_model_context(_cfg())
    baseline = _fixed_component_data()
    host_extincted = _fixed_component_data()
    agn_extincted = _fixed_component_data()
    baseline["log_ebv_gal"] = _log_positive(0.0)
    baseline["log_ebv_agn"] = _log_positive(0.0)
    host_extincted["log_ebv_gal"] = _log_positive(0.5)
    host_extincted["log_ebv_agn"] = _log_positive(0.0)
    agn_extincted["log_ebv_gal"] = _log_positive(0.0)
    agn_extincted["log_ebv_agn"] = _log_positive(0.5)

    tr_baseline = _deterministic_trace(context, baseline)
    tr_host = _deterministic_trace(context, host_extincted)
    tr_agn = _deterministic_trace(context, agn_extincted)

    assert np.sum(_site(tr_host, "torus_rest_sed")) < np.sum(_site(tr_baseline, "torus_rest_sed"))
    np.testing.assert_allclose(_site(tr_agn, "torus_rest_sed"), _site(tr_baseline, "torus_rest_sed"))
    assert np.sum(_site(tr_agn, "disk_rest_sed")) < np.sum(_site(tr_baseline, "disk_rest_sed"))


def test_evaluate_photometric_state_matches_deterministic_sites(monkeypatch):
    _patch_ssp(monkeypatch)
    context = build_model_context(_cfg())
    data = {"log_ebv_gal": _log_positive(0.2), "log_ebv_agn": _log_positive(0.1), "dust_alpha": np.array(2.0)}
    model = substitute(lambda: evaluate_photometric_state(context, include_components=True), data=data)
    trace_handler = trace(seed(model, 0))
    state = trace_handler()
    tr = trace_handler.trace

    for key in ("pred_fluxes", "agn_fluxes", "host_fluxes", "dust_fluxes", "nebular_fluxes", "total_rest_sed"):
        np.testing.assert_allclose(np.asarray(state[key], dtype=float), _site(tr, key))


def test_evaluate_photometric_state_can_return_component_fluxes_without_full_components(monkeypatch):
    _patch_ssp(monkeypatch)
    context = build_model_context(_cfg())
    data = {"log_ebv_gal": _log_positive(0.2), "log_ebv_agn": _log_positive(0.1), "dust_alpha": np.array(2.0)}
    model = substitute(
        lambda: evaluate_photometric_state(
            context,
            include_components=False,
            force_component_fluxes=True,
        ),
        data=data,
    )
    state = trace(seed(model, 0))()

    assert "total_rest_sed" not in state
    assert np.all(np.isfinite(np.asarray(state["pred_fluxes"], dtype=float)))
    assert np.all(np.isfinite(np.asarray(state["agn_fluxes"], dtype=float)))
    assert np.all(np.isfinite(np.asarray(state["host_fluxes"], dtype=float)))


def test_energy_balance_dust_sed_integrates_to_absorbed_luminosity(monkeypatch):
    _patch_ssp(monkeypatch)
    context = build_model_context(_cfg(rest_wave_max=2.3e9, n_wave=4096))
    tr = _deterministic_trace(context, {"log_ebv_gal": _log_positive(0.5), "log_ebv_agn": _log_positive(0.0), "dust_alpha": np.array(2.0)})

    rest_wave = _site(tr, "rest_wave")
    dust_luminosity = 10.0 ** float(_site(tr, "log_dust_luminosity_fit"))
    emitted_dust_luminosity = float(np.trapezoid(_site(tr, "dust_rest_sed"), x=rest_wave))

    assert dust_luminosity > 0.0
    np.testing.assert_allclose(emitted_dust_luminosity, dust_luminosity, rtol=2.0e-2, atol=0.0)


def test_dl07_uses_prospector_uniform_umin_prior_and_fixed_umax(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _cfg(fit_agn=False, rest_wave_max=2.3e9, n_wave=4096)
    cfg.galaxy.dust_model = "dl07"
    context = build_model_context(cfg)
    tr = trace(seed(lambda: grahsp_photometric_model(context, include_components=True), 0)).get_trace()

    assert isinstance(tr["dust_umin"]["fn"], dist.Uniform)
    assert float(tr["dust_umin"]["fn"].low) == pytest.approx(0.1)
    assert float(tr["dust_umin"]["fn"].high) == pytest.approx(25.0)
    wave = _site(tr, "rest_wave")
    dust_lnu = _site(tr, "dust_rest_sed") * wave**2 / 2.99792458e18
    emitted = -np.trapezoid(dust_lnu, 2.99792458e18 / wave)
    expected = 10.0 ** float(_site(tr, "log_dust_luminosity_fit"))
    assert emitted == pytest.approx(expected, rel=2.0e-3)


def test_host_capture_scales_energy_balance_dust(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _cfg(
        fit_agn=False,
        rest_wave_max=2.3e9,
        n_wave=4096,
        aperture_diameter_arcsec=[0.5],
    )
    cfg.likelihood.use_host_capture_model = True
    context = build_model_context(cfg)
    tr = _deterministic_trace(
        context,
        {
            "log_ebv_gal": _log_positive(0.5),
            "dust_alpha": np.array(2.0),
            "log_host_capture_scale_arcsec": np.log(3.0),
        },
    )

    capture = _site(tr, "host_capture_fraction_fluxes")
    np.testing.assert_allclose(capture, 0.25**2 / (0.25**2 + 3.0**2))
    assert float(_site(tr, "host_capture_slope_fit")) == 2.0
    assert "host_capture_slope" not in tr
    assert "log_host_capture_slope" not in tr
    assert np.all(capture < 1.0)
    uncaptured_host_source = _site(tr, "host_total_fluxes") + _site(tr, "dust_fluxes")
    captured_host_source = _site(tr, "host_capture_source_fluxes") * capture

    np.testing.assert_allclose(_site(tr, "host_capture_source_fluxes"), uncaptured_host_source)
    np.testing.assert_allclose(_site(tr, "pred_fluxes"), captured_host_source)
    assert np.all(_site(tr, "pred_fluxes") < uncaptured_host_source)


def test_psf_photometry_without_scale_infers_independent_host_capture(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _cfg(fit_agn=False)
    cfg.photometry = PhotometryData(
        filter_names=["f1", "f2", "f3"],
        fluxes=[1.0, 1.0, 1.0],
        errors=[0.1, 0.1, 0.1],
        photometry_method=["psf", "psf", "profile"],
    )
    cfg.filters = FilterSet(
        curves=[
            FilterCurve(
                name=name,
                wave=[1500.0, 2000.0, 2500.0],
                transmission=[0.0, 1.0, 0.0],
            )
            for name in ("f1", "f2", "f3")
        ]
    )
    cfg.likelihood.use_host_capture_model = True
    context = build_model_context(cfg)
    tr = _deterministic_trace(
        context,
        {
            "missing_psf_host_capture_fraction": np.array([0.35, 0.65]),
            "log_ebv_gal": _log_positive(0.5),
            "dust_alpha": np.array(2.0),
        },
    )

    assert "missing_psf_host_capture_fraction" in tr
    np.testing.assert_allclose(
        _site(tr, "host_capture_fraction_fluxes"),
        [0.35, 0.65, 1.0],
    )


def test_agn_off_mode_has_zero_agn_components_and_no_total_leak(monkeypatch):
    _patch_ssp(monkeypatch)
    context = build_model_context(_cfg(fit_agn=False))
    tr = _deterministic_trace(context, {"log_ebv_gal": _log_positive(0.2), "dust_alpha": np.array(2.0)})

    for key in ("agn_rest_sed", "disk_rest_sed", "torus_rest_sed", "feii_rest_sed", "line_rest_sed", "balmer_rest_sed"):
        assert np.allclose(_site(tr, key), 0.0)
    for key in ("agn_obs_sed", "disk_obs_sed", "torus_obs_sed", "feii_obs_sed", "line_obs_sed", "balmer_obs_sed"):
        assert np.allclose(_site(tr, key), 0.0)
    assert np.allclose(_site(tr, "total_rest_sed"), _site(tr, "host_total_rest_sed") + _site(tr, "dust_rest_sed"))
    assert np.allclose(_site(tr, "pred_fluxes"), _site(tr, "host_total_fluxes") + _site(tr, "dust_fluxes"))


def test_host_off_mode_has_zero_host_components_and_no_total_leak(monkeypatch):
    _patch_ssp(monkeypatch)
    context = build_model_context(_cfg(fit_host=False))
    tr = _deterministic_trace(context, {"log_agn_amp": np.array(np.log(1.0e34)), "fcov": np.array(0.2), "si": np.array(0.0)})

    for key in ("host_rest_sed", "host_total_rest_sed", "host_absorbed_rest_sed", "dust_rest_sed", "nebular_rest_sed"):
        assert np.allclose(_site(tr, key), 0.0)
    for key in ("host_obs_sed", "host_total_obs_sed", "dust_obs_sed", "nebular_obs_sed"):
        assert np.allclose(_site(tr, key), 0.0)
    assert np.allclose(_site(tr, "total_rest_sed"), _site(tr, "agn_rest_sed"))
    assert np.allclose(_site(tr, "pred_fluxes"), _site(tr, "agn_fluxes"))


def test_agn_disk_defaults_match_grahsp_support(monkeypatch):
    _patch_ssp(monkeypatch)
    context = build_model_context(_cfg(fit_host=False))
    tr = _deterministic_trace(context, {"log_agn_amp": np.array(np.log(1.0e34)), "fcov": np.array(0.2), "si": np.array(0.0)})

    assert "uv_slope_gt_pl_slope" not in tr
    assert _site(tr, "uv_slope") == 0.0
    assert tr["uv_slope"]["type"] == "deterministic"
    assert _site(tr, "pl_cutoff") == GRAHSP_PL_CUTOFF_A

    slope_prior = tr["pl_slope"]["fn"]
    bend_loc_prior = tr["pl_bend_loc"]["fn"]
    bend_width_prior = tr["pl_bend_width"]["fn"]
    assert np.isclose(slope_prior.low, -2.7)
    assert np.isclose(slope_prior.high, -1.0)
    assert np.isclose(bend_loc_prior.low, 500.0)
    assert np.isclose(bend_loc_prior.high, 1500.0)
    assert np.isclose(bend_width_prior.low, 0.1)
    assert np.isclose(bend_width_prior.high, 10.0)


def test_uv_slope_is_sampled_only_when_a_prior_is_supplied(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _cfg(fit_host=False)
    cfg.prior_config.agn.uv_slope = dist.TruncatedNormal(-0.6, 0.4, low=-1.5, high=0.3)
    context = build_model_context(cfg)
    tr = _deterministic_trace(context, {"log_agn_amp": np.array(np.log(1.0e34)), "fcov": np.array(0.2), "si": np.array(0.0)})

    assert tr["uv_slope"]["type"] == "sample"
    assert np.isclose(tr["uv_slope"]["fn"].low, -1.5)
    assert np.isclose(tr["uv_slope"]["fn"].high, 0.3)


def test_host_kinematics_default_off_skips_broadening_call(monkeypatch):
    _patch_ssp(monkeypatch)

    def _raise_if_called(*args, **kwargs):
        raise AssertionError("host broadening should be skipped when fit_host_kinematics=False")

    monkeypatch.setattr("jaxsedfit.model.agn._shift_and_broaden_single_spectrum_lnlam", _raise_if_called)
    monkeypatch.setattr("jaxsedfit.model.joint_spectrum._shift_and_broaden_single_spectrum_lnlam", _raise_if_called)
    monkeypatch.setattr("jaxsedfit.model.sed._shift_and_broaden_single_spectrum_lnlam", _raise_if_called)
    context = build_model_context(_cfg(fit_agn=False))
    tr = _deterministic_trace(context, {"log_ebv_gal": _log_positive(0.2), "dust_alpha": np.array(2.0)})

    assert "gal_v_kms" not in tr
    assert "gal_sigma_kms" not in tr
    assert np.all(np.isfinite(_site(tr, "pred_fluxes")))


def test_host_kinematics_flag_ignored_for_photometry_only(monkeypatch):
    _patch_ssp(monkeypatch)

    def _raise_if_called(*args, **kwargs):
        raise AssertionError("host broadening should be skipped for photometry-only SED fits")

    monkeypatch.setattr("jaxsedfit.model.agn._shift_and_broaden_single_spectrum_lnlam", _raise_if_called)
    monkeypatch.setattr("jaxsedfit.model.joint_spectrum._shift_and_broaden_single_spectrum_lnlam", _raise_if_called)
    monkeypatch.setattr("jaxsedfit.model.sed._shift_and_broaden_single_spectrum_lnlam", _raise_if_called)
    context = build_model_context(_cfg(fit_agn=False, fit_host_kinematics=True))
    tr = _deterministic_trace(context, {"log_ebv_gal": _log_positive(0.2), "dust_alpha": np.array(2.0)})

    assert "gal_v_kms" not in tr
    assert "gal_sigma_kms" not in tr
    assert np.all(np.isfinite(_site(tr, "pred_fluxes")))


def test_host_kinematics_enabled_with_spectroscopy_samples_and_broadens(monkeypatch):
    _patch_ssp(monkeypatch)
    calls = {"n": 0}

    def _identity_broaden(lnwave, spectrum, v_kms, sigma_kms):
        calls["n"] += 1
        return spectrum

    monkeypatch.setattr("jaxsedfit.model.agn._shift_and_broaden_single_spectrum_lnlam", _identity_broaden)
    monkeypatch.setattr("jaxsedfit.model.joint_spectrum._shift_and_broaden_single_spectrum_lnlam", _identity_broaden)
    monkeypatch.setattr("jaxsedfit.model.sed._shift_and_broaden_single_spectrum_lnlam", _identity_broaden)
    context = build_model_context(_cfg(fit_agn=False, fit_host_kinematics=True, spectroscopy_enabled=True))
    tr = _deterministic_trace(
        context,
        {
            "gal_v_kms": np.array(0.0),
            "gal_sigma_kms": np.array(150.0),
            "log_ebv_gal": _log_positive(0.2),
            "dust_alpha": np.array(2.0),
        },
    )

    assert calls["n"] == 1
    assert "gal_v_kms" in tr
    assert "gal_sigma_kms" in tr


def test_joint_continuum_stage_keeps_feii_and_balmer_but_omits_lines(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _cfg(fit_host=False, spectroscopy_enabled=True)
    cfg.agn.fit_lines = True
    cfg.agn.fit_feii = True
    cfg.agn.fit_balmer_continuum = True
    context = build_model_context(cfg)

    tr = trace(
        seed(
            lambda: grahsp_photometric_model(
                context,
                include_sed_agn_features=True,
                include_spectral_features=True,
                include_spectral_lines=False,
            ),
            jax.random.PRNGKey(41),
        )
    ).get_trace()

    assert "spectral_feii_norm" in tr
    assert "spectral_balmer_norm" in tr
    assert not any(name.startswith("spectral_line_amp") for name in tr)
    assert not any(name.startswith("spectral_line_fwhm") for name in tr)


def test_stage_one_keeps_smooth_features_but_omits_lines_and_bal(monkeypatch):
    from jaxsedfit.spectral.defaults import build_default_bal_components
    from jaxsedfit.spectral.api import make_custom_component

    _patch_ssp(monkeypatch)
    cfg = _cfg(fit_host=False, spectroscopy_enabled=True)
    cfg.agn.fit_lines = True
    cfg.agn.fit_feii = True
    cfg.agn.fit_balmer_continuum = True
    additive = make_custom_component(
        "additive",
        {"amplitude": dist.Delta(1.0e-3)},
        lambda wave, params, metadata: jnp.ones_like(wave) * params["amplitude"],
    )
    cfg.agn.custom_components = (
        *build_default_bal_components(np.ones(3)),
        additive,
    )
    context = build_model_context(cfg)

    tr = trace(
        seed(
            lambda: grahsp_photometric_model(
                context,
                include_sed_agn_features=True,
                include_spectral_features=True,
                include_spectral_lines=False,
                include_spectral_bal=False,
            ),
            jax.random.PRNGKey(42),
        )
    ).get_trace()

    assert "spectral_feii_norm" in tr
    assert "spectral_balmer_norm" in tr
    assert "spectral_custom_additive_model" in tr
    assert not any(name.startswith("spectral_custom_bal") for name in tr)
    assert not any(name.startswith("spectral_line_amp") for name in tr)


def test_agn_only_context_skips_host_ssp_loading(monkeypatch):
    monkeypatch.setattr("jaxsedfit.context.ssp._SSP_DATA_CACHE", {})
    monkeypatch.setattr("jaxsedfit.context.ssp._HOST_BASIS_CACHE", {})

    def _raise_if_called(*args, **kwargs):
        raise AssertionError("AGN-only contexts should not load host SSP templates")

    monkeypatch.setattr("jaxsedfit.context.ssp._load_ssp_templates", _raise_if_called)
    context = build_model_context(_cfg(fit_host=False))

    assert context.ssp_data.ssp_flux.shape == (1, 1, 1)
    assert context.host_basis.rest_llambda.shape[-1] == context.rest_wave.size
    assert np.allclose(context.host_basis.rest_llambda, 0.0)


def test_host_only_context_skips_agn_template_loading(monkeypatch):
    _patch_ssp(monkeypatch)
    monkeypatch.setattr("jaxsedfit.context.templates._TEMPLATE_CACHE", {})
    monkeypatch.setattr("jaxsedfit.context.templates._REST_TEMPLATE_CACHE", {})

    def _raise_loadtxt(*args, **kwargs):
        raise AssertionError("Host-only contexts should not load FeII or AGN emission-line templates")

    monkeypatch.setattr("jaxsedfit.context.templates.np.loadtxt", _raise_loadtxt)
    context = build_model_context(_cfg(fit_agn=False))

    assert np.allclose(np.asarray(context.feii_template_on_rest_jax, dtype=float), 0.0)
    assert np.asarray(context.templates.line_wave, dtype=float).size == 1


def test_disabled_balmer_continuum_skips_balmer_kernel(monkeypatch):
    _patch_ssp(monkeypatch)

    def _raise_if_called(*args, **kwargs):
        raise AssertionError("Balmer continuum should be skipped unless fit_balmer_continuum=True")

    monkeypatch.setattr("jaxsedfit.model.agn._balmer_continuum_jax", _raise_if_called)
    monkeypatch.setattr("jaxsedfit.model.sed._balmer_continuum_jax", _raise_if_called)
    context = build_model_context(_cfg(fit_balmer_continuum=False))
    tr = _deterministic_trace(
        context,
        {
            **_fixed_component_data(),
            "balmer_norm": np.array(0.2),
            "balmer_tau": np.array(1.0),
            "balmer_vel": np.array(3000.0),
        },
    )

    assert "balmer_norm" not in tr
    assert "balmer_tau" not in tr
    assert "balmer_vel" not in tr
    assert np.allclose(_site(tr, "balmer_rest_sed"), 0.0)
    assert np.allclose(_site(tr, "balmer_obs_sed"), 0.0)


def test_feii_broadening_default_off_uses_direct_template(monkeypatch):
    _patch_ssp(monkeypatch)

    def _raise_if_called(*args, **kwargs):
        raise AssertionError("FeII broadening should be skipped unless fit_feii_broadening=True")

    monkeypatch.setattr("jaxsedfit.model.agn._feii_component", _raise_if_called)
    monkeypatch.setattr("jaxsedfit.model.sed._feii_component", _raise_if_called)
    context = build_model_context(_cfg(fit_feii_broadening=False))
    tr = _deterministic_trace(
        context,
        {
            **_fixed_component_data(),
            "feii_norm": np.array(1.0),
            "feii_fwhm": np.array(3000.0),
            "feii_shift": np.array(0.0),
        },
    )

    assert "feii_norm" in tr
    assert "feii_fwhm" not in tr
    assert "feii_shift" not in tr
    assert np.any(_site(tr, "feii_rest_sed") > 0.0)


def test_feii_broadening_enabled_samples_and_calls_kernel(monkeypatch):
    _patch_ssp(monkeypatch)
    calls = {"n": 0}

    def _identity_feii(wave, template_flux_on_wave, norm, fwhm_kms, shift_frac):
        calls["n"] += 1
        return norm * template_flux_on_wave

    monkeypatch.setattr("jaxsedfit.model.agn._feii_component", _identity_feii)
    monkeypatch.setattr("jaxsedfit.model.sed._feii_component", _identity_feii)
    context = build_model_context(_cfg(fit_feii_broadening=True))
    tr = _deterministic_trace(context, _fixed_component_data())

    assert calls["n"] == 1
    assert "feii_fwhm" in tr
    assert "feii_shift" in tr


def test_spectral_engine_owns_feii_and_balmer_components(monkeypatch):
    _patch_ssp(monkeypatch)

    def _raise_native_feii(*args, **kwargs):
        raise AssertionError("Native SED FeII should be skipped when the shared spectral model owns FeII")

    def _raise_native_balmer(*args, **kwargs):
        raise AssertionError("Native SED Balmer continuum should be skipped when the shared spectral model owns it")

    def _stub_spectral_engine(wave_obs, redshift, continuum_mjy, cfg, *args, **kwargs):
        assert cfg.agn.fit_feii is True
        assert cfg.agn.fit_balmer_continuum is True
        np.testing.assert_allclose(np.asarray(args[1]), context.templates.feii_wave)
        return {
            "total": continuum_mjy,
            "line_broad": np.zeros_like(np.asarray(wave_obs, dtype=float)),
            "line_narrow": np.zeros_like(np.asarray(wave_obs, dtype=float)),
            "feii": np.zeros_like(np.asarray(wave_obs, dtype=float)),
            "balmer": np.zeros_like(np.asarray(wave_obs, dtype=float)),
            "state": {},
            "component_config": object(),
        }

    def _stub_smooth_feature_photometry(context, *args, **kwargs):
        zeros = jnp.zeros_like(jnp.asarray(context.fluxes))
        return zeros, zeros, zeros

    monkeypatch.setattr("jaxsedfit.model.agn._feii_component", _raise_native_feii)
    monkeypatch.setattr("jaxsedfit.model.sed._feii_component", _raise_native_feii)
    monkeypatch.setattr("jaxsedfit.model.agn._balmer_continuum_jax", _raise_native_balmer)
    monkeypatch.setattr("jaxsedfit.model.sed._balmer_continuum_jax", _raise_native_balmer)
    monkeypatch.setattr("jaxsedfit.model.joint_spectrum._evaluate_spectral_components", _stub_spectral_engine)
    monkeypatch.setattr("jaxsedfit.model.sed._evaluate_spectral_components", _stub_spectral_engine)
    monkeypatch.setattr("jaxsedfit.model.joint_spectrum._project_spectral_smooth_state_filters", _stub_smooth_feature_photometry)
    monkeypatch.setattr("jaxsedfit.model.sed._project_spectral_smooth_state_filters", _stub_smooth_feature_photometry)

    cfg = _cfg(
        spectroscopy_enabled=True,
        fit_feii_broadening=True,
        fit_balmer_continuum=True,
    )
    cfg.likelihood.fit_spectrum_scale = False
    cfg.agn.fit_lines = False
    cfg.agn.fit_feii = True
    cfg.agn.fit_balmer_continuum = True
    cfg.agn.use_smart_line_priors = False
    context = build_model_context(cfg)
    tr = _deterministic_trace(context, _fixed_component_data())

    assert "feii_norm" not in tr
    assert "feii_fwhm" not in tr
    assert "feii_shift" not in tr
    assert "balmer_norm" not in tr
    assert "balmer_tau" not in tr
    assert "balmer_vel" not in tr
    assert np.allclose(_site(tr, "feii_rest_sed"), 0.0)
    assert np.allclose(_site(tr, "feii_obs_sed"), 0.0)
    assert np.allclose(_site(tr, "balmer_rest_sed"), 0.0)
    assert np.allclose(_site(tr, "balmer_obs_sed"), 0.0)


def test_plotted_component_sites_are_attenuated_likelihood_components(monkeypatch):
    _patch_ssp(monkeypatch)
    context = build_model_context(_cfg())
    tr = _deterministic_trace(context, {"log_ebv_gal": _log_positive(0.2), "log_ebv_agn": _log_positive(0.1), "dust_alpha": np.array(2.0)})

    rest_wave = _site(tr, "rest_wave")
    obs_wave = _site(tr, "obs_wave")
    redshift = float(_site(tr, "redshift_fit"))
    igm = np.asarray(context.fixed_igm_jax, dtype=float)
    d_l = float(np.asarray(context.fixed_luminosity_distance_m_jax))
    for rest_key, obs_key in (
        ("host_rest_sed", "host_obs_sed"),
        ("dust_rest_sed", "dust_obs_sed"),
        ("disk_rest_sed", "disk_obs_sed"),
        ("torus_rest_sed", "torus_obs_sed"),
        ("feii_rest_sed", "feii_obs_sed"),
        ("line_rest_sed", "line_obs_sed"),
        ("balmer_rest_sed", "balmer_obs_sed"),
        ("agn_rest_sed", "agn_obs_sed"),
        ("total_rest_sed", "total_obs_sed"),
    ):
        expected = np.asarray(_redshift_to_obs(rest_wave, _site(tr, rest_key) * igm, obs_wave, redshift, d_l))
        assert np.allclose(_site(tr, obs_key), expected, rtol=2.0e-10, atol=1.0e-40)

    projected_total = np.asarray(_project_filters(_site(tr, "total_obs_sed"), context.packed_filters_jax))
    projected_coarse_nebular_lines = np.asarray(_project_filters(_site(tr, "nebular_lines_obs_sed"), context.packed_filters_jax))
    corrected_total = projected_total - projected_coarse_nebular_lines + _site(tr, "nebular_lines_fluxes")
    assert np.allclose(_site(tr, "pred_fluxes"), corrected_total, rtol=2.0e-10, atol=1.0e-30)
    assert np.asarray(_site(tr, "nebular_lines_local_obs_wave")).size > np.asarray(_site(tr, "nebular_lines_obs_sed")).size


def test_fast_fixed_filter_projection_matches_legacy_photometry(monkeypatch):
    _patch_ssp(monkeypatch)
    fast_cfg = _cfg(n_wave=256)
    slow_cfg = _cfg(n_wave=256)
    fast_cfg.likelihood.use_fast_photometry_projection = True
    fast_cfg.likelihood.use_local_line_photometry = False
    slow_cfg.likelihood.use_fast_photometry_projection = False
    slow_cfg.likelihood.use_local_line_photometry = False
    fast_context = build_model_context(fast_cfg)
    slow_context = build_model_context(slow_cfg)

    fast_tr = _deterministic_likelihood_trace(fast_context, _fixed_component_data())
    slow_tr = _deterministic_likelihood_trace(slow_context, _fixed_component_data())

    np.testing.assert_allclose(_site(fast_tr, "pred_fluxes"), _site(slow_tr, "pred_fluxes"), rtol=2.0e-12, atol=1.0e-30)


def test_component_prediction_uses_fast_fixed_filter_projection(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _cfg(n_wave=256)
    cfg.likelihood.use_fast_photometry_projection = True
    cfg.likelihood.use_local_line_photometry = False
    context = build_model_context(cfg)
    data = _fixed_component_data()

    def _raise_project_filters(*args, **kwargs):
        raise AssertionError("Component photometry should use fixed projection matrices.")

    monkeypatch.setattr("jaxsedfit.model.photometry._project_filters", _raise_project_filters)
    monkeypatch.setattr("jaxsedfit.model.sed._project_filters", _raise_project_filters)
    tr = _deterministic_trace(context, data)

    assert np.all(np.isfinite(_site(tr, "pred_fluxes")))
    assert np.all(np.isfinite(_site(tr, "agn_fluxes")))
    assert np.all(np.isfinite(_site(tr, "host_fluxes")))


def test_fixed_local_nebular_line_cache_matches_exact_projection(monkeypatch):
    _patch_ssp(monkeypatch)

    def _nebular_cfg(*, use_cache):
        cfg = _cfg(fit_agn=False, n_wave=128, rest_wave_max=10000.0)
        cfg.photometry = PhotometryData(filter_names=["ha"], fluxes=[1.0], errors=[0.1])
        cfg.filters = FilterSet(
            curves=[
                FilterCurve(
                    name="ha",
                    wave=[620.0, 690.0, 760.0],
                    transmission=[0.0, 1.0, 0.0],
                )
            ],
        )
        cfg.likelihood.use_fast_photometry_projection = True
        cfg.likelihood.use_local_line_photometry = True
        cfg.likelihood.use_fixed_local_line_cache = use_cache
        cfg.likelihood.variability_uncertainty = False
        cfg.nebular = NebularConfig(enabled=True, f_esc=0.0, f_dust=0.0, zgas=0.02, logU=-2.0, ne=100.0, lines_width=300.0)
        return cfg

    data = _fixed_component_data()
    cached_context = build_model_context(_nebular_cfg(use_cache=True))
    exact_context = build_model_context(_nebular_cfg(use_cache=False))
    assert cached_context.fixed_local_nebular_line_projection_cache_jax is not None
    assert exact_context.fixed_local_nebular_line_projection_cache_jax is None

    cached = _site(_deterministic_likelihood_trace(cached_context, data), "pred_fluxes")
    exact = _site(_deterministic_likelihood_trace(exact_context, data), "pred_fluxes")

    np.testing.assert_allclose(cached, exact, rtol=5.0e-4, atol=1.0e-30)

    line_lumin = jnp.ones(cached_context.nebular_templates_jax.line_wave_a.shape)

    def cached_projection(width_kms):
        return jnp.sum(_project_fixed_cached_local_nebular_line_filters(cached_context, line_lumin, width_kms, 0.2))

    def exact_projection(width_kms):
        return jnp.sum(_project_integrated_local_line_filters(
            exact_context,
            exact_context.nebular_templates_jax.line_wave_a,
            line_lumin,
            width_kms,
            0.2,
            exact_context.fixed_redshift_jax,
            exact_context.fixed_luminosity_distance_m_jax,
            exact_context.fixed_igm_jax,
        ))

    widths = jnp.geomspace(1.05, 9.5e4, 21)
    cached_fluxes = jax.vmap(cached_projection)(widths)
    exact_fluxes = jax.vmap(exact_projection)(widths)
    np.testing.assert_allclose(cached_fluxes, exact_fluxes, rtol=5.0e-4, atol=1.0e-30)

    cached_gradients = jax.vmap(jax.grad(cached_projection))(widths)
    exact_gradients = jax.vmap(jax.grad(exact_projection))(widths)
    gradient_scale = jnp.maximum(jnp.max(jnp.abs(exact_gradients)), 1.0e-30)
    assert float(jnp.max(jnp.abs(cached_gradients - exact_gradients)) / gradient_scale) < 0.05


def test_predict_supports_lightweight_and_median_modes(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _cfg(n_wave=64)
    cfg.likelihood.use_fast_photometry_projection = True
    cfg.likelihood.use_local_line_photometry = False
    fitter = JAXSEDFit(cfg)
    init_trace = trace(seed(lambda: grahsp_photometric_model(fitter.context, include_components=False), 0)).get_trace()
    fitter.samples = {
        name: np.repeat(np.asarray(site["value"])[None, ...], 3, axis=0)
        for name, site in init_trace.items()
        if site.get("type") == "sample" and not site.get("is_observed", False)
    }

    phot = fitter.predict(kind="photometry", max_draws=2)
    full = fitter.predict(kind="plot", max_draws=1)
    median = fitter.predict_median(kind="photometry")

    assert "pred_fluxes" in phot
    assert "variable_agn_fluxes" in phot
    assert "constant_agn_fluxes" in phot
    assert {
        "sed_chi2",
        "sed_n_eff",
        "sed_reduced_chi2",
        "spectroscopy_chi2",
        "spectroscopy_n_eff",
        "spectroscopy_reduced_chi2",
        "joint_chi2",
        "joint_n_eff",
        "joint_reduced_chi2",
    } <= set(phot)
    assert "total_obs_sed" not in phot
    assert phot["pred_fluxes"].shape[0] == 2
    assert "total_obs_sed" in full
    assert full["pred_fluxes"].shape[0] == 1
    assert median["pred_fluxes"].shape[0] == 1


def test_local_line_photometry_improves_coarse_grid_line_projection(monkeypatch):
    _patch_ssp(monkeypatch)

    def _line_cfg(n_wave, *, local_lines):
        cfg = _cfg(fit_host=False, n_wave=n_wave, rest_wave_max=2000.0)
        cfg.photometry = PhotometryData(filter_names=["ha"], fluxes=[1.0], errors=[0.1])
        cfg.filters = FilterSet(
            curves=[
                FilterCurve(
                    name="ha",
                    wave=[650.0, 690.0, 730.0],
                    transmission=[0.0, 1.0, 0.0],
                )
            ],
        )
        cfg.likelihood.use_fast_photometry_projection = True
        cfg.likelihood.use_local_line_photometry = local_lines
        cfg.likelihood.variability_uncertainty = False
        cfg.nebular.enabled = False
        cfg.agn.fit_balmer_continuum = False
        return cfg

    data = _fixed_component_data()
    data["log_broad_line_width_kms"] = np.array(np.log(1200.0))
    data["log_narrow_line_width_kms"] = np.array(np.log(1200.0))
    data["feii_norm"] = np.array(0.0)

    coarse_legacy = _site(
        _deterministic_likelihood_trace(build_model_context(_line_cfg(64, local_lines=False)), data),
        "pred_fluxes",
    )
    coarse_local = _site(
        _deterministic_likelihood_trace(build_model_context(_line_cfg(64, local_lines=True)), data),
        "pred_fluxes",
    )
    fine_reference = _site(
        _deterministic_likelihood_trace(build_model_context(_line_cfg(4096, local_lines=False)), data),
        "pred_fluxes",
    )

    legacy_error = np.abs(coarse_legacy - fine_reference)
    local_error = np.abs(coarse_local - fine_reference)

    assert not np.allclose(coarse_local, coarse_legacy)
    assert np.all(local_error < legacy_error)


def test_component_prediction_uses_local_agn_line_photometry(monkeypatch):
    _patch_ssp(monkeypatch)

    cfg = _cfg(fit_host=False, n_wave=64, rest_wave_max=2000.0)
    cfg.photometry = PhotometryData(filter_names=["ha"], fluxes=[1.0], errors=[0.1])
    cfg.filters = FilterSet(
        curves=[
            FilterCurve(
                name="ha",
                wave=[650.0, 690.0, 730.0],
                transmission=[0.0, 1.0, 0.0],
            )
        ],
    )
    cfg.likelihood.use_fast_photometry_projection = False
    cfg.likelihood.use_local_line_photometry = True
    cfg.likelihood.variability_uncertainty = False
    cfg.nebular.enabled = False
    cfg.agn.fit_balmer_continuum = False
    context = build_model_context(cfg)

    data = _fixed_component_data()
    data["log_broad_line_width_kms"] = np.array(np.log(1200.0))
    data["log_narrow_line_width_kms"] = np.array(np.log(1200.0))
    data["feii_norm"] = np.array(0.0)
    predictive = _deterministic_trace(context, data)
    likelihood = _deterministic_likelihood_trace(context, data)

    np.testing.assert_allclose(_site(predictive, "pred_fluxes"), _site(likelihood, "pred_fluxes"), rtol=2.0e-10, atol=1.0e-30)
    np.testing.assert_allclose(_site(predictive, "agn_fluxes"), _site(likelihood, "pred_fluxes"), rtol=2.0e-10, atol=1.0e-30)


def test_fixed_local_line_cache_matches_exact_local_line_projection(monkeypatch):
    _patch_ssp(monkeypatch)

    def _line_cfg(*, use_cache):
        cfg = _cfg(fit_host=False, n_wave=64, rest_wave_max=2000.0)
        cfg.photometry = PhotometryData(filter_names=["ha"], fluxes=[1.0], errors=[0.1])
        cfg.filters = FilterSet(
            curves=[
                FilterCurve(
                    name="ha",
                    wave=[650.0, 690.0, 730.0],
                    transmission=[0.0, 1.0, 0.0],
                )
            ],
        )
        cfg.likelihood.use_fast_photometry_projection = True
        cfg.likelihood.use_local_line_photometry = True
        cfg.likelihood.use_fixed_local_line_cache = use_cache
        cfg.likelihood.variability_uncertainty = False
        cfg.nebular.enabled = False
        cfg.agn.fit_balmer_continuum = False
        return cfg

    data = _fixed_component_data()
    data["log_broad_line_width_kms"] = np.array(np.log(1200.0))
    data["log_narrow_line_width_kms"] = np.array(np.log(1200.0))
    data["feii_norm"] = np.array(0.0)

    cached_context = build_model_context(_line_cfg(use_cache=True))
    exact_context = build_model_context(_line_cfg(use_cache=False))
    cached = _site(_deterministic_likelihood_trace(cached_context, data), "pred_fluxes")
    exact = _site(_deterministic_likelihood_trace(exact_context, data), "pred_fluxes")

    np.testing.assert_allclose(cached, exact, rtol=5.0e-4, atol=1.0e-30)

    line_lumin = jnp.ones(cached_context.templates.line_wave.shape)

    def cached_projection(width_kms):
        return jnp.sum(_project_fixed_cached_local_line_filters(cached_context, line_lumin, width_kms, 0.3))

    def exact_projection(width_kms):
        return jnp.sum(_project_local_line_filters(
            exact_context,
            exact_context.templates.line_wave,
            line_lumin,
            width_kms,
            0.3,
            exact_context.fixed_redshift_jax,
            exact_context.fixed_luminosity_distance_m_jax,
            exact_context.fixed_igm_jax,
        ))

    widths = jnp.geomspace(1.05, 9.5e4, 21)
    np.testing.assert_allclose(
        jax.vmap(cached_projection)(widths),
        jax.vmap(exact_projection)(widths),
        rtol=5.0e-4,
        atol=1.0e-30,
    )
    cached_gradients = jax.vmap(jax.grad(cached_projection))(widths)
    exact_gradients = jax.vmap(jax.grad(exact_projection))(widths)
    gradient_scale = jnp.maximum(jnp.max(jnp.abs(exact_gradients)), 1.0e-30)
    assert float(jnp.max(jnp.abs(cached_gradients - exact_gradients)) / gradient_scale) < 0.05


def test_local_line_photometry_improves_redshift_fit_line_projection(monkeypatch):
    _patch_ssp(monkeypatch)

    def _line_cfg(n_wave, *, local_lines):
        cfg = _cfg(fit_host=False, n_wave=n_wave, rest_wave_max=2000.0)
        cfg.observation.redshift_mode = "fit"
        cfg.observation.redshift_err = 0.01
        cfg.photometry = PhotometryData(filter_names=["ha"], fluxes=[1.0], errors=[0.1])
        cfg.filters = FilterSet(
            curves=[
                FilterCurve(
                    name="ha",
                    wave=[650.0, 690.0, 730.0],
                    transmission=[0.0, 1.0, 0.0],
                )
            ],
        )
        cfg.likelihood.use_fast_photometry_projection = True
        cfg.likelihood.use_local_line_photometry = local_lines
        cfg.likelihood.variability_uncertainty = False
        cfg.nebular.enabled = False
        cfg.agn.fit_balmer_continuum = False
        return cfg

    data = _fixed_component_data()
    data["redshift"] = np.array(0.05)
    data["log_broad_line_width_kms"] = np.array(np.log(1200.0))
    data["log_narrow_line_width_kms"] = np.array(np.log(1200.0))
    data["feii_norm"] = np.array(0.0)

    coarse_legacy = _site(
        _deterministic_likelihood_trace(build_model_context(_line_cfg(64, local_lines=False)), data),
        "pred_fluxes",
    )
    coarse_local = _site(
        _deterministic_likelihood_trace(build_model_context(_line_cfg(64, local_lines=True)), data),
        "pred_fluxes",
    )
    fine_reference = _site(
        _deterministic_likelihood_trace(build_model_context(_line_cfg(4096, local_lines=False)), data),
        "pred_fluxes",
    )

    legacy_error = np.abs(coarse_legacy - fine_reference)
    local_error = np.abs(coarse_local - fine_reference)

    assert not np.allclose(coarse_local, coarse_legacy)
    assert np.all(local_error < legacy_error)


def _host_spectrum_around_halpha(monkeypatch, *, emission=True, photometry=True):
    _patch_ssp(monkeypatch)
    cfg = _cfg(fit_agn=False, spectroscopy_enabled=True, n_wave=256)
    wave = np.linspace(6700.0, 7100.0, 401)  # H-alpha at z = 0.05 is near 6891 A
    cfg.spectroscopy = SpectroscopyData(wave_obs=wave, fluxes=np.ones_like(wave), errors=np.full_like(wave, 0.1),
                                        resolving_power=2000.0)
    cfg.nebular.emission = emission
    if not photometry:
        cfg.photometry = None
        cfg.filters = FilterSet()
    tr = _deterministic_trace(build_model_context(cfg), {"log_ebv_gal": _log_positive(0.1), "dust_alpha": np.array(2.0)})
    return wave, _site(tr, "spec_host_model_fluxes")


def test_joint_spectrum_host_includes_nebular_lines(monkeypatch):
    wave, with_lines = _host_spectrum_around_halpha(monkeypatch)
    _, without_lines = _host_spectrum_around_halpha(monkeypatch, emission=False)
    halpha = np.argmin(np.abs(wave - 6562.8 * 1.05))

    # Line-to-continuum contrast at H-alpha; the nebular continuum also raises the edge.
    assert with_lines[halpha] / with_lines[0] > 1.5 * without_lines[halpha] / without_lines[0]


def test_spectrum_only_host_has_no_nebular_lines(monkeypatch):
    wave, with_lines = _host_spectrum_around_halpha(monkeypatch, photometry=False)
    _, without_lines = _host_spectrum_around_halpha(monkeypatch, emission=False, photometry=False)

    assert np.allclose(with_lines, without_lines)


def _birth_cloud_trace(monkeypatch, *, enabled, ratio=0.44):
    _patch_ssp(monkeypatch)
    cfg = _cfg(fit_agn=False, n_wave=256)
    cfg.galaxy.differential_attenuation = enabled
    cfg.galaxy.old_to_young_ebv_ratio = ratio
    return _deterministic_trace(build_model_context(cfg), {"log_ebv_gal": _log_positive(0.2), "dust_alpha": np.array(2.0)})


def test_differential_attenuation_off_and_unit_ratio_match(monkeypatch):
    off = _birth_cloud_trace(monkeypatch, enabled=False)
    unit = _birth_cloud_trace(monkeypatch, enabled=True, ratio=1.0)

    assert "ebv_gal_young_fit" not in off
    np.testing.assert_allclose(_site(unit, "pred_fluxes"), _site(off, "pred_fluxes"), rtol=1e-10)
    np.testing.assert_allclose(_site(unit, "log_dust_luminosity_fit"), _site(off, "log_dust_luminosity_fit"), rtol=1e-10)


def test_differential_attenuation_dims_young_light_into_dust(monkeypatch):
    off = _birth_cloud_trace(monkeypatch, enabled=False)
    on = _birth_cloud_trace(monkeypatch, enabled=True)

    np.testing.assert_allclose(_site(on, "ebv_gal_young_fit"), 0.2 / 0.44)
    assert np.all(_site(on, "pred_fluxes") < _site(off, "pred_fluxes"))
    assert _site(on, "log_dust_luminosity_fit") > _site(off, "log_dust_luminosity_fit")


@pytest.mark.parametrize("f_esc, f_dust", [(0.0, 0.2), (0.25, 0.3), (1.0, 0.0)])
def test_birth_cloud_ionizing_budget_on_both_grids(monkeypatch, f_esc, f_dust):
    _patch_ssp(monkeypatch)
    cfg = _cfg(fit_agn=False, spectroscopy_enabled=True, n_wave=256)
    cfg.galaxy.differential_attenuation = True
    pixels = np.array([800.0, 900.0, 911.0, 912.0, 913.0, 950.0, 1050.0])
    cfg.spectroscopy = SpectroscopyData(
        wave_obs=pixels * 1.05, fluxes=np.ones_like(pixels), errors=np.ones_like(pixels)
    )
    # Isolate the stellar budget. Turning off emission alone retains ionizing absorption.
    cfg.nebular.emission = False
    data = {"log_ebv_gal": _log_positive(0.02), "dust_alpha": np.array(2.0)}
    if 0.0 < f_esc < 1.0:
        # Exercise sampled values distinct from both configuration defaults.
        cfg.prior_config.nebular.f_esc = dist.Normal(0.2, 0.1)
        cfg.prior_config.nebular.f_dust = dist.Normal(0.5, 0.1)
        data["nebular_f_esc"] = np.array(f_esc)
        data["nebular_f_dust_fraction"] = np.array(f_dust / (1.0 - f_esc))
    else:
        cfg.nebular.f_esc = f_esc
        cfg.nebular.f_dust = f_dust
    cfg.nebular.enabled = False
    clear = _deterministic_trace(build_model_context(cfg), data)
    cfg.nebular.enabled = True
    context = build_model_context(cfg)
    tr = _deterministic_trace(context, data)
    wave = np.asarray(context.rest_wave)
    for site, grid in (("host_rest_sed", wave), ("spec_host_model_fluxes", pixels)):
        reference = _site(clear, site)
        assert np.any(reference[grid < 912.0] > 0.0)
        np.testing.assert_allclose(_site(tr, site), reference * np.where(grid < 912.0, f_esc, 1.0), rtol=1e-8)

    # Integrate both screens independently of the model's internal dust terms.
    basis = context.host_basis_jax
    mass = _site(tr, "formed_stellar_mass") * _site(tr, "host_ssp_weights")
    stars = np.einsum("ij,ijk->k", mass, np.asarray(basis.rest_llambda)) * float(basis.rest_llambda_scale)
    ionizing = np.sum(mass * np.asarray(basis.ly_lum_per_msun))
    assert ionizing > 0.0
    for model, escape, direct in ((clear, 1.0, 0.0), (tr, f_esc, f_dust)):
        incident = stars * np.where(wave < 912.0, escape, 1.0)
        absorbed = np.trapezoid(incident - _site(model, "host_rest_sed"), wave)
        dust = 10.0 ** _site(model, "log_dust_luminosity_fit")
        np.testing.assert_allclose(dust, absorbed + direct * ionizing, rtol=1e-8)


def test_spectrum_agn_variability_factor_is_bluer_when_brighter():
    from jaxsedfit.model.agn_variability import _spectrum_agn_variability_factor

    rest = np.array([1500.0, 3000.0, 5100.0, 10000.0, 1.0e5])
    bright = np.asarray(_spectrum_agn_variability_factor(np.log(1.3), 0.5, rest, 5100.0))
    faint = np.asarray(_spectrum_agn_variability_factor(np.log(0.7), 0.5, rest, 5100.0))

    assert bright[2] == pytest.approx(1.3)
    assert faint[2] == pytest.approx(0.7)
    # Fractional change grows toward the blue in both directions, and the factor stays positive.
    assert np.all(np.diff(bright) < 0.0)
    assert np.all(np.diff(faint) > 0.0)
    assert np.all(faint > 0.0)
    gray = np.asarray(_spectrum_agn_variability_factor(np.log(1.3), 0.0, rest, 5100.0))
    np.testing.assert_allclose(gray, 1.3)


def _variability_cfg(n_spectra):
    cfg = _cfg(spectroscopy_enabled=True, n_wave=256)
    cfg.likelihood.fit_spectrum_scale = False
    cfg.agn.fit_lines = False
    cfg.agn.use_smart_line_priors = False
    if n_spectra > 1:
        cfg.spectroscopy = [
            SpectroscopyData(wave_obs=[1200.0, 1500.0, 1800.0], fluxes=[1.0] * 3, errors=[0.1] * 3),
            SpectroscopyData(wave_obs=[1300.0, 1600.0, 1900.0], fluxes=[1.2] * 3, errors=[0.1] * 3),
        ]
    return cfg


@pytest.mark.parametrize("n_spectra", [1, 2])
def test_spectrum_agn_variability_rescales_disk_and_torus_not_host(monkeypatch, n_spectra):
    from jaxsedfit.model.agn_variability import _spectrum_agn_variability_factor

    _patch_ssp(monkeypatch)
    base_cfg = _variability_cfg(n_spectra)
    base_cfg.likelihood.fit_spectrum_agn_variability = False
    base = _deterministic_trace(build_model_context(base_cfg), _fixed_component_data())

    cfg = _variability_cfg(n_spectra)
    context = build_model_context(cfg)
    z = np.array([1.5, -1.0][:n_spectra]) if n_spectra > 1 else np.array(1.5)
    data = {
        **_fixed_component_data(),
        "spectrum_agn_variability_z": z,
        "agn_variability_index": np.array(0.5),
        "agn_responsivity_torus": np.array(0.3),
    }
    tr = _deterministic_trace(context, data)

    assert "spectrum_agn_variability_z" not in base
    assert np.shape(tr["spectrum_agn_variability_z"]["value"]) == (() if n_spectra == 1 else (n_spectra,))
    sigma = float(_site(tr, "spectrum_agn_variability_sigma_ln"))
    assert sigma == pytest.approx(0.1 * np.log(10.0))
    np.testing.assert_allclose(_site(tr, "spectrum_agn_log_amplitude"), sigma * z)

    index = np.asarray(context.spec_spectrum_index, dtype=int)
    rest = np.asarray(context.spec_wave_obs, dtype=float) / (1.0 + 0.05)
    pixel_log_amp = (sigma * np.atleast_1d(z))[index]
    factor = np.asarray(_spectrum_agn_variability_factor(pixel_log_amp, 0.5, rest, 5100.0))

    np.testing.assert_allclose(_site(tr, "spec_host_model_fluxes"), _site(base, "spec_host_model_fluxes"))
    torus_factor = np.exp(0.3 * pixel_log_amp)
    np.testing.assert_allclose(_site(tr, "spec_torus_model_fluxes"), torus_factor * _site(base, "spec_torus_model_fluxes"), rtol=1e-10)
    np.testing.assert_allclose(_site(tr, "spec_disk_model_fluxes"), factor * _site(base, "spec_disk_model_fluxes"), rtol=1e-10)
    np.testing.assert_allclose(
        _site(tr, "spec_continuum_model_fluxes") - _site(base, "spec_continuum_model_fluxes"),
        (factor - 1.0) * _site(base, "spec_disk_model_fluxes")
        + (torus_factor - 1.0) * _site(base, "spec_torus_model_fluxes"),
        rtol=1e-8,
        atol=1e-12 * np.max(np.abs(_site(base, "spec_continuum_model_fluxes"))),
    )
    # The photometry is the reference state and is unchanged.
    np.testing.assert_allclose(_site(tr, "pred_fluxes"), _site(base, "pred_fluxes"))


@pytest.mark.parametrize("joint", [False, True])
def test_variability_component_sums_responsive_agn_parts(monkeypatch, joint):
    from jaxsedfit.model.agn_variability import _broad_line_responsivity

    _patch_ssp(monkeypatch)
    cfg = _variability_cfg(1) if joint else _cfg()
    cfg.likelihood.variability_uncertainty = True
    context = build_model_context(cfg)
    data = dict(_fixed_component_data())
    index = 0.5
    resp = {part: mean for part, (mean, _) in cfg.likelihood.agn_variability_responsivity.items()}
    if joint:
        index, resp["torus"] = 0.8, 0.45
        data.update({
            "spectrum_agn_variability_z": np.array(0.3),
            "agn_variability_index": np.array(index),
            "agn_responsivity_torus": np.array(resp["torus"]),
        })
    tr = _deterministic_trace(context, data)

    # Only the spectral term samples the index and responsivities; photometry alone uses the prior means.
    assert ("agn_variability_index" in tr) == joint
    assert ("agn_responsivity_torus" in tr) == joint
    rest = np.array([context.filters[0].effective_wavelength]) / (1.0 + 0.05)
    expected = (
        (rest / 5100.0) ** (-index) * _site(tr, "disk_fluxes")
        + np.asarray(_broad_line_responsivity({k: np.asarray(v) for k, v in resp.items()}, rest)) * _site(tr, "line_bl_fluxes")
        + resp["feii"] * _site(tr, "feii_fluxes")
        + resp["balmer_continuum"] * _site(tr, "balmer_fluxes")
        + resp["torus"] * _site(tr, "torus_fluxes")
    )
    np.testing.assert_allclose(_site(tr, "variability_component_fluxes"), expected, rtol=1e-6)


def test_broad_line_responsivity_follows_line_families():
    from jaxsedfit.model.agn_variability import _broad_line_responsivity

    resp = {"broad_uv": 0.3, "broad_mgii": 0.45, "broad_balmer": 0.65}
    got = np.asarray(_broad_line_responsivity(resp, np.array([1549.0, 2798.0, 4861.0, 6563.0])))
    np.testing.assert_allclose(got, [0.3, 0.45, 0.65, 0.65])


def test_spectral_engine_applies_variability_factors_to_broad_features_only():
    from numpyro.handlers import seed as nseed, substitute as nsub
    from jaxsedfit.spectral.components import SpectralComponentConfig, evaluate_joint_spectral_components

    wave = np.linspace(4000.0, 7000.0, 400)
    cfg = SpectralComponentConfig(use_lines=True, tied_lines=True, use_feii=False, use_balmer_continuum=False)

    def run(factors):
        fn = nseed(lambda: evaluate_joint_spectral_components(wave, 0.05, np.ones_like(wave), config=cfg,
                                                              variability_factors=factors), 3)
        return fn()

    ref = run(None)
    f = np.linspace(0.8, 1.4, wave.size)
    var = run({"line_broad": f, "feii": f, "balmer": f})
    np.testing.assert_allclose(var["line_narrow"], ref["line_narrow"])
    np.testing.assert_allclose(var["line_broad"], f * ref["line_broad"])
    np.testing.assert_allclose(var["total"] - ref["total"], (f - 1.0) * (ref["line_broad"] + ref["feii"] + ref["balmer"]), atol=1e-12)
    np.testing.assert_allclose(var["feii_reference"], ref["feii"])


@pytest.mark.parametrize("calibration", ["point_source", "aperture"])
def test_spectrum_aperture_and_seeing_set_host_and_agn_capture(monkeypatch, calibration):
    from jaxsedfit.context.spectral_data import spectral_aperture_capture_tables

    _patch_ssp(monkeypatch)
    base_cfg = _cfg(spectroscopy_enabled=True, n_wave=256)
    base_cfg.agn.fit_lines = False
    base_cfg.likelihood.fit_spectrum_scale = False
    base = _deterministic_trace(build_model_context(base_cfg), _fixed_component_data())

    cfg = _cfg(spectroscopy_enabled=True, n_wave=256)
    cfg.agn.fit_lines = False
    cfg.likelihood.fit_spectrum_scale = False
    cfg.likelihood.use_host_capture_model = True
    cfg.photometry.photometry_method = ["model"]
    cfg.spectroscopy.aperture_diameter_arcsec = 3.0
    cfg.spectroscopy.psf_fwhm_arcsec = 1.5
    cfg.spectroscopy.flux_calibration = calibration
    tr = _deterministic_trace(
        build_model_context(cfg), {**_fixed_component_data(), "log_host_capture_scale_arcsec": np.array(np.log(2.0))}
    )

    host_table, agn_capture = spectral_aperture_capture_tables([3.0], [1.5], [calibration])
    from jaxsedfit.context.spectral_data import SPEC_CAPTURE_LOG_R_GRID

    expected_host = np.interp(np.log(2.0), SPEC_CAPTURE_LOG_R_GRID, host_table[0])
    np.testing.assert_allclose(_site(tr, "spectrum_host_capture_fraction"), [expected_host], rtol=1e-8)
    np.testing.assert_allclose(_site(tr, "spec_host_model_fluxes"), expected_host * _site(base, "spec_host_model_fluxes"), rtol=1e-8)
    np.testing.assert_allclose(_site(tr, "spec_disk_model_fluxes"), agn_capture[0] * _site(base, "spec_disk_model_fluxes"), rtol=1e-8)
    # Total-flux photometry is unchanged.
    np.testing.assert_allclose(_site(tr, "pred_fluxes"), _site(base, "pred_fluxes"), rtol=1e-8)
    if calibration == "point_source":
        assert agn_capture[0] == 1.0
    else:
        assert 0.9 < agn_capture[0] < 0.95


def test_subset_prediction_samples_spans_all_draws():
    """max_draws thins evenly over the whole draw axis (all chains), not the first draws."""
    draws = {"a": np.arange(2000.0), "b": np.arange(4000.0).reshape(2000, 2), "scalar": np.float64(3.0)}
    out = JAXSEDFit._subset_prediction_samples(draws, 256)
    assert out["a"].shape == (256,)
    assert out["b"].shape == (256, 2)
    assert out["a"][0] == 0 and out["a"][-1] == 1999
    # every one of four 500-draw chains (stored chain after chain) contributes about a quarter
    counts = np.bincount((out["a"] // 500).astype(int), minlength=4)
    assert counts.min() >= 60
    np.testing.assert_array_equal(out["b"][:, 0], 2 * out["a"])
    assert float(out["scalar"]) == 3.0
    assert np.array_equal(JAXSEDFit._subset_prediction_samples(draws, 256)["a"], out["a"])
    assert JAXSEDFit._subset_prediction_samples(draws, None)["a"].shape == (2000,)
    assert JAXSEDFit._subset_prediction_samples(draws, 5000)["a"].shape == (2000,)
    assert JAXSEDFit._subset_prediction_samples(draws, 0)["a"].shape == (1,)
