import numpy as np
import pytest
import jax
import jax.numpy as jnp
import numpyro.distributions as dist
from types import SimpleNamespace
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
    RedshiftPriorConfig,
    SpectroscopyData,
    fit_config_from_mapping,
)
from jaxsedfit.fitting.core import JAXSEDFit, _joint_dense_mass_blocks
from jaxsedfit.model.constants import (
    GRAHSP_BIATTENUATION_BREAK_A,
    GRAHSP_PL_BEND_LOC_A,
    GRAHSP_PL_BEND_WIDTH,
    GRAHSP_PL_CUTOFF_A,
    GRAHSP_SI_ABS_LAM_A,
    GRAHSP_SI_ABS_WIDTH_A,
    GRAHSP_SI_EM_LAM_A,
    GRAHSP_SI_EM_WIDTH_A,
    GRAHSP_TORUS_NORM_A,
    C_MS,
)
from jaxsedfit.model.dust import (
    _band_transmitted_fraction,
    _absorbed_line_luminosity,
    _attenuation_transmitted_fraction,
    _attenuation_curve,
    _apply_biattenuation,
    _host_dust_emission,
)
from jaxsedfit.model.aperture import _apply_extended_capture
from jaxsedfit.model.agn_variability import _agn_variability_nev
from jaxsedfit.model.agn import (
    _balmer_continuum_jax,
    _default_log_agn_amp_prior,
    _feii_component,
    _powerlaw_jax,
    _torus_component,
)
from jaxsedfit.model.likelihood import _chi2_upper_limit, photometric_loglike
from jaxsedfit.model.line_profiles import _flux_conserving_line_gaussians, _line_gaussians
from jaxsedfit.model.metallicity import _gal_lgmet_to_absolute_z, _lgmet_weights
from jaxsedfit.context.igm import _build_fixed_igm_jax as _igm_transmission
from jaxsedfit.model.photometry import (
    _local_flux_conserving_line_grid,
    _project_integrated_local_line_filters,
    _project_filters,
    _redshift_to_obs,
)
from jaxsedfit.model.joint_spectrum import (
    _evaluate_spectral_components,
    _project_spectral_custom_state_filters,
    _project_spectral_line_state_filters,
)
from jaxsedfit.model.priors import _sample_bounded_normal
from jaxsedfit.model.sed import (
    evaluate_sed_model,
    grahsp_photometric_model,
    photometric_log_likelihood,
    sed_numpyro_model,
    spectroscopic_log_likelihood,
)
from jaxsedfit.spectral.api import SpectralComponentConfig, make_custom_component
from jaxsedfit.context.igm import _build_fixed_igm_jax, _build_igm_cache_jax
from jaxsedfit.context.ssp import _surviving_fraction_for_imf
from jaxsedfit.context.build import build_model_context
from jaxsedfit.data.filters import load_filter_curve
from jaxsedfit.context.build import ModelContext
from jaxsedfit.context.bandpasses import (
    PackedFilterCurvesJax,
    PackedFilters,
    PackedFiltersJax,
    _build_filter_projection_matrices_for_redshift,
    _build_fixed_filter_projection_matrices,
    _load_filter_responses,
    _mw_band_attenuation_factor,
    _mw_pixel_attenuation_factor,
)
from jaxsedfit.context.ssp import (
    SSPData,
    _HOST_BASIS_CACHE,
    _build_host_basis,
    _lnu_lsun_per_hz_to_llambda_w_per_a_np,
)
from jaxsedfit.context.templates import _DALE2014_CACHE, _load_templates, _load_vendored_dale2014_templates


def test_agn_variability_cap_is_smooth_and_positive():
    max_nev = 0.1
    # Put the empirical relation at the configured cap, where a hard minimum
    # previously introduced a derivative discontinuity.
    crossing_lbol_w = 10.0 ** ((-1.43 - np.log10(max_nev)) / 0.74 + 45.0) / 1.0e7

    def capped_nev(log_lbol_w):
        return _agn_variability_nev(jnp.exp(log_lbol_w), max_nev)

    log_crossing = jnp.log(crossing_lbol_w)
    value = capped_nev(log_crossing)
    gradient = jax.grad(capped_nev)(log_crossing)
    curvature = jax.grad(jax.grad(capped_nev))(log_crossing)
    assert float(value) > 0.0
    assert float(value) <= max_nev
    assert np.isfinite(float(gradient))
    assert np.isfinite(float(curvature))


def test_likelihood_defaults_include_local_line_photometry():
    cfg = LikelihoodConfig()
    assert not hasattr(cfg, "use_absolute_flux_scale_prior")
    assert not hasattr(cfg, "absolute_flux_scale_prior_sigma_dex")
    assert cfg.use_local_line_photometry is True
    assert cfg.local_nebular_line_uncertainty_dex == pytest.approx(0.3)
    assert cfg.fit_agn_systematics_width is True
    assert cfg.agn_systematics_width_prior_scale == pytest.approx(0.20)
    assert cfg.likelihood_family == "student_t"
    assert cfg.student_t_df == pytest.approx(5.0)


@pytest.mark.parametrize("redshift", [-0.1, np.nan, np.inf])
def test_observation_rejects_invalid_redshift(redshift):
    with pytest.raises(ValueError, match="finite and strictly positive"):
        Observation(redshift=redshift).validate()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rest_wave_min": 0.0},
        {"rest_wave_min": 1000.0, "rest_wave_max": 1000.0},
        {"n_wave": 1},
        {"sfh_n_steps": 1},
        {"stellar_metallicity": 0.0},
        {"stellar_metallicity_scatter": -0.1},
    ],
)
def test_galaxy_rejects_invalid_internal_grids(kwargs):
    with pytest.raises(ValueError):
        GalaxyConfig(**kwargs).validate()


def test_inline_templates_require_explicit_wavelength_units():
    cfg = AGNConfig(
        feii_template=FeIITemplate(wave=[1000.0, 2000.0], lumin=[1.0, 1.0]),
        emission_line_template=EmissionLineTemplate(
            wave=[5000.0], lumin_blagn=[1.0], lumin_sy2=[1.0], lumin_liner=[1.0]
        ),
    )
    with pytest.raises(ValueError, match="wavelength_unit is required"):
        cfg.validate()


def test_photometry_method_is_normalized_metadata_only():
    phot = PhotometryData(
        filter_names=["u", "g", "r", "i"],
        fluxes=[1.0, 2.0, 3.0, 4.0],
        errors=[0.1, 0.1, 0.1, 0.1],
        photometry_method=["PSF", " profile ", " catalog ", None],
    )
    phot.validate()

    assert phot.photometry_method == ["psf", "profile", "catalog", None]

    bad = PhotometryData(
        filter_names=["u"],
        fluxes=[1.0],
        errors=[0.1],
        photometry_method=["adaptive-secret-method"],
    )
    with pytest.raises(ValueError, match="Unknown photometry_method"):
        bad.validate()


def test_total_flux_photometry_bypasses_host_capture_scale(monkeypatch):
    class _SSPData:
        ssp_lgmet = np.array([-1.0, 0.0])
        ssp_lg_age_gyr = np.array([-1.0, 0.0])
        ssp_wave = np.array([900.0, 2000.0, 5000.0, 10000.0])
        ssp_flux = np.ones((2, 2, 4))

    monkeypatch.setattr("jaxsedfit.context.ssp._load_ssp_templates", lambda fn: _SSPData())
    methods = ["psf", "aperture", "fiber", "profile", "auto", "model", "cmodel", "petrosian", "catalog"]
    cfg = FitConfig(
        observation=Observation(object_id="obj", redshift=0.1),
        photometry=PhotometryData(
            filter_names=[f"f{i}" for i in range(len(methods))],
            fluxes=np.ones(len(methods)),
            errors=np.full(len(methods), 0.1),
            psf_fwhm_arcsec=np.full(len(methods), 2.0),
            photometry_method=methods,
        ),
        filters=FilterSet(
            curves=[
                FilterCurve(name=f"f{i}", wave=[1000.0, 2000.0, 3000.0], transmission=[0.0, 1.0, 0.0])
                for i in range(len(methods))
            ]
        ),
        galaxy=GalaxyConfig(dsps_ssp_fn="fake.h5", n_wave=64),
        agn=AGNConfig(),
        likelihood=LikelihoodConfig(use_host_capture_model=True),
        inference=InferenceConfig(map_steps=2),
    )

    context = build_model_context(cfg)

    assert context.photometry_total_capture.tolist() == [
        False, False, False, True, True, True, True, True, False
    ]


def _local_projection_context(filter_wave, filter_trans):
    filter_wave = np.asarray(filter_wave, dtype=float)
    filter_trans = np.asarray(filter_trans, dtype=float)
    denom = np.trapezoid(filter_trans, filter_wave)
    eff_wave = np.trapezoid(filter_wave * filter_trans, filter_wave) / denom
    return SimpleNamespace(
        rest_wave_jax=jax.numpy.asarray(np.linspace(1000.0, 10000.0, 512), dtype=jax.numpy.float64),
        packed_filter_curves_jax=PackedFilterCurvesJax(
            wave=jax.numpy.asarray(filter_wave[None, :], dtype=jax.numpy.float64),
            transmission=jax.numpy.asarray(filter_trans[None, :], dtype=jax.numpy.float64),
            denom=jax.numpy.asarray([denom], dtype=jax.numpy.float64),
            valid_mask=jax.numpy.asarray(np.ones((1, filter_wave.size), dtype=bool)),
        ),
        filter_effective_wavelength_jax=jax.numpy.asarray([eff_wave], dtype=jax.numpy.float64),
    )


def test_spectral_line_state_filter_projection_conserves_flux():
    wave = np.linspace(4800.0, 5200.0, 401)
    transmission = np.ones_like(wave)
    context = SimpleNamespace(
        packed_filter_curves_jax=PackedFilterCurvesJax(
            wave=jnp.asarray(wave[None, :]),
            transmission=jnp.asarray(transmission[None, :]),
            denom=jnp.asarray([np.trapezoid(transmission, wave)]),
            valid_mask=jnp.ones((1, wave.size), dtype=bool),
        ),
        filter_effective_wavelength_jax=jnp.asarray([5000.0]),
    )
    sigma_ln = 0.002
    state = {
        "line_amp_per_component": jnp.asarray([1.0]),
        "line_mu_per_component": jnp.asarray([np.log(5000.0)]),
        "line_sig_per_component": jnp.asarray([sigma_ln]),
        "line_broad_mask_per_component": jnp.asarray([1.0]),
    }

    projected = float(_project_spectral_line_state_filters(context, state, 0.0)[0])
    dense_wave = np.linspace(4700.0, 5300.0, 200_001)
    fnu = np.exp(-0.5 * ((np.log(dense_wave) - np.log(5000.0)) / sigma_ln) ** 2)
    conversion = 1.0e-10 / 299792458.0 * 1.0e29
    flambda = fnu / (conversion * dense_wave**2)
    inside = (dense_wave >= wave[0]) & (dense_wave <= wave[-1])
    expected = conversion * 5000.0**2 * np.trapezoid(flambda[inside], dense_wave[inside]) / (wave[-1] - wave[0])

    assert projected == pytest.approx(expected, rel=2.0e-3)


def _constant_bal_tau_for_filter_test(wave, params, metadata):
    del metadata
    return jnp.ones_like(wave) * params["tau_peak"]


def test_bal_disk_decrement_is_integrated_on_native_filter_grid():
    wave = np.linspace(1400.0, 1600.0, 301)
    transmission = 1.0 - np.abs(wave - 1500.0) / 100.0
    context = _local_projection_context(wave, transmission)
    disk_fnu = 2.0 + 0.002 * (wave - 1400.0)
    bal = make_custom_component(
        "bal_native",
        {
            "tau_peak": dist.Delta(np.log(2.0)),
            "covering": dist.Delta(0.4),
        },
        _constant_bal_tau_for_filter_test,
        metadata={"component_type": "bal_absorption"},
    )
    cfg = SpectralComponentConfig(use_lines=False, custom_components=(bal,))
    state = {
        f"custom:{bal.prefix}": {
            "tau_peak": np.log(2.0),
            "covering": 0.4,
        }
    }

    projected, broad, narrow = _project_spectral_custom_state_filters(
        context,
        state,
        0.0,
        cfg,
        bal_continuum_mjy=jnp.asarray(disk_fnu[None, :]),
    )

    bal_decrement_fnu = disk_fnu * (0.8 - 1.0)
    conversion = 1.0e-10 / 299792458.0 * 1.0e29
    flambda = bal_decrement_fnu / (conversion * wave**2)
    expected_flambda = np.trapezoid(flambda * transmission, wave) / np.trapezoid(
        transmission, wave
    )
    expected = conversion * float(context.filter_effective_wavelength_jax[0]) ** 2 * expected_flambda
    assert float(projected[0]) == pytest.approx(expected, rel=1.0e-10)
    np.testing.assert_allclose(broad, 0.0)
    np.testing.assert_allclose(narrow, 0.0)


def _dense_nebular_line_filter_flux(context, *, line_wave, line_lumin, width_kms, luminosity_distance_m=1.0e20):
    line_wave = float(line_wave)
    line_lumin = float(line_lumin)
    width_kms = float(width_kms)
    fwhm_wave = max(line_wave * width_kms / 299792.458, 1.0e-8)
    sigma = fwhm_wave / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    rest_wave = line_wave + np.linspace(-8.0, 8.0, 20001) * fwhm_wave
    z = (rest_wave - line_wave) / sigma
    rest_lumin = line_lumin * np.exp(-0.5 * z * z) / (sigma * np.sqrt(2.0 * np.pi))
    filt_wave = np.asarray(context.packed_filter_curves_jax.wave[0])
    filt_trans = np.asarray(context.packed_filter_curves_jax.transmission[0])
    trans = np.interp(rest_wave, filt_wave, filt_trans, left=0.0, right=0.0)
    distance_scale = 4.0 * np.pi * luminosity_distance_m**2
    numer = np.trapezoid(trans * rest_lumin / distance_scale, rest_wave)
    f_lambda = numer / float(context.packed_filter_curves_jax.denom[0])
    eff_wave = float(context.filter_effective_wavelength_jax[0])
    return 1.0e-10 / 299792458.0 * 1.0e29 * eff_wave * eff_wave * f_lambda


@pytest.mark.parametrize(
    ("case", "filter_wave", "filter_trans", "line_wave", "line_lumin", "width_kms", "rtol"),
    [
        (
            "very narrow filter",
            np.linspace(4998.0, 5002.0, 401),
            np.ones(401),
            5000.0,
            100.0,
            500.0,
            3.0e-2,
        ),
        (
            "line near filter edge",
            np.linspace(5000.0, 5100.0, 501),
            np.ones(501),
            5002.0,
            100.0,
            300.0,
            3.0e-2,
        ),
        (
            "high equivalent width scaling",
            np.linspace(4900.0, 5100.0, 501),
            np.maximum(1.0 - np.abs(np.linspace(4900.0, 5100.0, 501) - 5000.0) / 100.0, 0.0),
            5000.0,
            1.0e6,
            1000.0,
            3.0e-2,
        ),
        (
            "very narrow line width",
            np.linspace(4990.0, 5010.0, 1001),
            np.ones(1001),
            5000.0,
            100.0,
            20.0,
            3.0e-2,
        ),
    ],
)
def test_local_nebular_line_projection_matches_dense_edge_cases(
    case,
    filter_wave,
    filter_trans,
    line_wave,
    line_lumin,
    width_kms,
    rtol,
):
    context = _local_projection_context(filter_wave, filter_trans)
    local = float(
        _project_integrated_local_line_filters(
            context,
            jax.numpy.asarray([line_wave], dtype=jax.numpy.float64),
            jax.numpy.asarray([line_lumin], dtype=jax.numpy.float64),
            width_kms,
            0.0,
            0.0,
            1.0e20,
            jax.numpy.ones_like(context.rest_wave_jax),
        )[0]
    )
    dense = _dense_nebular_line_filter_flux(
        context,
        line_wave=line_wave,
        line_lumin=line_lumin,
        width_kms=width_kms,
    )

    assert local == pytest.approx(dense, rel=rtol), case


def test_spectral_config_broadening_convolution_default_and_validation():
    assert AGNConfig().broadening_convolution == "fft"
    assert AGNConfig().feature_grid_size == 2048
    assert AGNConfig(broadening_convolution="direct").broadening_convolution == "direct"
    with pytest.raises(ValueError, match="broadening_convolution"):
        AGNConfig(broadening_convolution="scipy")
    with pytest.raises(ValueError, match="feature_grid_size"):
        AGNConfig(feature_grid_size=128)


def test_photometry_method_is_normalized_metadata_only():
    phot = PhotometryData(
        filter_names=["u", "g", "r", "i"],
        fluxes=[1.0, 2.0, 3.0, 4.0],
        errors=[0.1, 0.1, 0.1, 0.1],
        photometry_method=["PSF", " profile ", " catalog ", None],
    )
    phot.validate()

    assert phot.photometry_method == ["psf", "profile", "catalog", None]

    bad = PhotometryData(
        filter_names=["u"],
        fluxes=[1.0],
        errors=[0.1],
        photometry_method=["adaptive-secret-method"],
    )
    with pytest.raises(ValueError, match="Unknown photometry_method"):
        bad.validate()


def test_public_model_names_delegate_to_legacy_implementations(monkeypatch):
    import jaxsedfit.model.sed as modelmod

    calls = {}

    def _legacy_model(*args, **kwargs):
        calls["model"] = (args, kwargs)
        return "model"

    def _legacy_eval(*args, **kwargs):
        calls["eval"] = (args, kwargs)
        return "state"

    def _phot_like(*args, **kwargs):
        calls["phot"] = (args, kwargs)
        return "phot"

    def _spec_like(*args, **kwargs):
        calls["spec"] = (args, kwargs)
        return "spec"

    monkeypatch.setattr(modelmod, "grahsp_photometric_model", _legacy_model)
    monkeypatch.setattr(modelmod, "evaluate_photometric_state", _legacy_eval)
    monkeypatch.setattr(modelmod, "photometric_loglike", _phot_like)
    monkeypatch.setattr(modelmod, "spectroscopic_loglike", _spec_like)

    assert sed_numpyro_model("ctx", include_components=True) == "model"
    assert evaluate_sed_model("ctx", return_state=False) == "state"
    assert photometric_log_likelihood("pred", obs_fluxes="obs") == "phot"
    assert spectroscopic_log_likelihood("pred", obs_fluxes="obs") == "spec"
    assert calls["model"][0] == ("ctx",)
    assert calls["model"][1]["include_components"] is True
    assert calls["eval"][1]["return_state"] is False
    assert calls["phot"][1]["obs_fluxes"] == "obs"
    assert calls["spec"][1]["obs_fluxes"] == "obs"


def test_prior_config_object_exposes_flat_mapping():
    prior = PriorConfig(
        redshift=RedshiftPriorConfig(z_grid=[0.1, 0.2, 0.3], pdf=[0.2, 0.6, 0.2]),
        stellar_mass=dist.Uniform(8.0, 12.0),
    )
    prior.agn.log_amp = dist.Normal(44.0, 1.0)
    prior.agn.log_broad_line_width_kms = dist.TruncatedNormal(
        np.log(3000.0),
        0.4,
        low=np.log(1000.0),
        high=np.log(15000.0),
    )
    mapping = prior.to_mapping()

    assert "redshift_pdf" in mapping
    assert isinstance(mapping["log_stellar_mass"], dist.Uniform)
    assert "mass_metallicity_relation" not in mapping
    assert isinstance(mapping["log_agn_amp"], dist.Normal)
    assert float(mapping["log_agn_amp"].loc) == pytest.approx(44.0)
    width_prior = mapping["log_broad_line_width_kms"]
    assert width_prior.__class__.__name__ == "TwoSidedTruncatedDistribution"
    assert float(width_prior.base_dist.loc) == pytest.approx(np.log(3000.0))
    assert float(width_prior.base_dist.scale) == pytest.approx(0.4)
    assert float(width_prior.low) == pytest.approx(np.log(1000.0))
    assert float(width_prior.high) == pytest.approx(np.log(15000.0))


def test_agn_disk_is_normalized_at_5100_angstrom():
    wave = np.asarray([2500.0, 5100.0, 10000.0])
    disk = np.asarray(_powerlaw_jax(wave, 2.0, 0.0, -1.0, 5100.0, 1000.0, 10.0, 0.0))

    assert disk[1] == pytest.approx(2.0)
    assert np.all(np.isfinite(disk))
    assert np.all(disk > 0.0)


def test_default_agn_amplitude_prior_allows_weak_agn():
    context = SimpleNamespace(
        fluxes=np.asarray([1.0, 5.0, 2.0]),
        positive_detected_mask=np.asarray([True, True, True]),
        filters=[
            SimpleNamespace(effective_wavelength=2500.0),
            SimpleNamespace(effective_wavelength=5600.0),
            SimpleNamespace(effective_wavelength=22000.0),
        ],
        luminosity_distance_m=1.0e26,
    )
    prior = _default_log_agn_amp_prior(context, redshift=0.1)

    seeded_loc = np.log(4.0 * np.pi * context.luminosity_distance_m**2 * (C_MS / (5600.0e-10)) * 5.0e-29)
    assert float(prior.loc) == pytest.approx(seeded_loc - 4.0)
    assert float(prior.scale) == pytest.approx(3.0)


def test_agn_disk_powerlaw_slopes_and_cutoff_are_in_wavelength_space():
    blue_wave = np.asarray([2500.0, 5000.0])
    red_wave = np.asarray([10000.0, 20000.0])
    blue = np.asarray(_powerlaw_jax(blue_wave, 1.0, -0.5, -2.0, 5100.0, 7000.0, 1000.0, 0.0))
    red = np.asarray(_powerlaw_jax(red_wave, 1.0, -0.5, -2.0, 5100.0, 7000.0, 1000.0, 0.0))
    cutoff = np.asarray(_powerlaw_jax(np.asarray([500.0, 5000.0]), 1.0, -0.5, -2.0, 5100.0, 7000.0, 1000.0, 1000.0))
    no_cutoff = np.asarray(_powerlaw_jax(np.asarray([500.0, 5000.0]), 1.0, -0.5, -2.0, 5100.0, 7000.0, 1000.0, 0.0))

    assert blue[1] < blue[0]
    assert red[1] < red[0]
    assert cutoff[0] > no_cutoff[0] * 0.8
    assert cutoff[1] < no_cutoff[1]


def _grahsp_activatepl_sbpl_nm(wave_nm, norm, lam1, lam2, x0_nm, xbrk_nm, bend_width_nm):
    q = np.log(wave_nm / xbrk_nm) / bend_width_nm
    qpiv = np.log(x0_nm / xbrk_nm) / bend_width_nm
    return (
        norm
        * (wave_nm / x0_nm) ** ((lam1 + lam2 + 2.0) / 2.0)
        * ((np.exp(q) + np.exp(-q)) / (np.exp(qpiv) + np.exp(-qpiv))) ** ((lam2 - lam1) / 2.0 * bend_width_nm)
        * (x0_nm / wave_nm)
    )


def test_agn_disk_grahsp_default_wavelength_parameters_are_converted_to_angstroms():
    assert GRAHSP_PL_BEND_LOC_A == pytest.approx(100.0 * 10.0)
    assert GRAHSP_PL_BEND_WIDTH == pytest.approx(10.0)
    assert GRAHSP_PL_CUTOFF_A == pytest.approx(10000.0 * 10.0)

    wave_a = np.asarray([700.0, 1000.0, 2500.0, 5100.0, 20000.0, 100000.0])
    wave_nm = wave_a / 10.0
    grahsp_nm = _grahsp_activatepl_sbpl_nm(
        wave_nm,
        norm=2.0,
        lam1=0.0,
        lam2=-1.0,
        x0_nm=510.0,
        xbrk_nm=100.0,
        bend_width_nm=10.0,
    )
    grahsp_nm *= -np.expm1(-(10000.0 / wave_nm))
    jaxsedfit_a = np.asarray(
        _powerlaw_jax(
            wave_a,
            norm=2.0,
            lam1=0.0,
            lam2=-1.0,
            x0=5100.0,
            xbrk=GRAHSP_PL_BEND_LOC_A,
            bend_width=GRAHSP_PL_BEND_WIDTH,
            cutoff=GRAHSP_PL_CUTOFF_A,
        )
    )

    np.testing.assert_allclose(jaxsedfit_a, grahsp_nm, rtol=1.0e-12, atol=0.0)


def test_flux_conserving_lines_preserve_integrated_luminosity():
    wave = np.linspace(4500.0, 5500.0, 20001)
    line = np.asarray(_flux_conserving_line_gaussians(wave, np.asarray([5000.0]), np.asarray([3.0]), 300.0))

    assert np.trapezoid(line, x=wave) == pytest.approx(3.0, rel=2.0e-4)


def test_absorbed_line_luminosity_uses_conserved_integrated_energy():
    line_wave = np.asarray([1000.0, 5000.0])
    line_lumin = np.asarray([2.0, 3.0])
    ebv = 0.2
    curve = np.asarray(_attenuation_curve(line_wave, -1.2, -3.0, 1.2, GRAHSP_BIATTENUATION_BREAK_A))
    expected = np.sum(line_lumin * (1.0 - 10 ** (ebv * curve / -2.5)))

    absorbed = _absorbed_line_luminosity(
        line_wave,
        line_lumin,
        ebv,
        -1.2,
        -3.0,
        1.2,
        GRAHSP_BIATTENUATION_BREAK_A,
    )

    assert float(absorbed) == pytest.approx(expected, rel=1.0e-12)


def test_bounded_physical_priors_have_supported_nonzero_edge_gradients():
    specs = {
        "sfh_age": (0.0, 1.0, -4.0, 2.0),
        "sfh_tau": (0.0, 1.0, np.log(0.03), np.log(30.0)),
        "stellar_metallicity": (-1.0, 0.5, -2.0, -0.5),
        "dust_alpha": (2.0, 0.4, 0.5, 4.0),
        "nebular_logu": (-2.0, 0.3, -4.0, -1.0),
        "nebular_z": (0.02, 0.01, 1.0e-4, 0.05),
        "nebular_ne": (100.0, 100.0, 10.0, 1000.0),
        "line_width": (300.0, 100.0, 1.0, 1.0e5),
    }
    prior_config = {
        name: {
            "dist": "TruncatedNormal",
            "loc": loc,
            "scale": scale,
            "low": low - abs(high - low),
            "high": high + abs(high - low),
        }
        for name, (loc, scale, low, high) in specs.items()
    }

    def model():
        for name, (loc, scale, low, high) in specs.items():
            _sample_bounded_normal(prior_config, name, loc, scale, low, high)

    tr = trace(seed(model, 123)).get_trace()
    for name, (_, _, low, high) in specs.items():
        fn = tr[name]["fn"]
        assert float(np.asarray(fn.support.lower_bound)) == pytest.approx(low)
        assert float(np.asarray(fn.support.upper_bound)) == pytest.approx(high)
        span = high - low
        for value in (low + 0.01 * span, high - 0.01 * span):
            gradient = jax.grad(lambda x: fn.log_prob(x))(value)
            assert np.isfinite(float(gradient))
            assert abs(float(gradient)) > 0.0


def test_local_nebular_line_grid_converges_at_filter_edge():
    """Bound sparse-quadrature error where a line crosses a sharp band edge."""
    line_wave = 5000.0
    line_lumin = np.asarray([1.0])
    width_kms = 300.0
    fwhm = line_wave * width_kms / 299792.458
    edge_offsets = np.asarray([-1.0, -0.5, 0.0, 0.5, 1.0])

    sparse_wave, sparse_lumin = _local_flux_conserving_line_grid(
        np.asarray([line_wave]), line_lumin, width_kms
    )
    dense_wave, dense_lumin = _local_flux_conserving_line_grid(
        np.asarray([line_wave]), line_lumin, width_kms, n_local=4097
    )
    sparse_wave = np.asarray(sparse_wave[0])
    sparse_lumin = np.asarray(sparse_lumin[0])
    dense_wave = np.asarray(dense_wave[0])
    dense_lumin = np.asarray(dense_lumin[0])

    sparse_flux = []
    dense_flux = []
    for offset in edge_offsets:
        edge_center = line_wave + offset * fwhm
        # A deliberately severe edge that ramps from zero to unity over two
        # line FWHM; ordinary broadband edges are generally much smoother.
        sparse_trans = np.clip((sparse_wave - edge_center) / (2.0 * fwhm) + 0.5, 0.0, 1.0)
        dense_trans = np.clip((dense_wave - edge_center) / (2.0 * fwhm) + 0.5, 0.0, 1.0)
        sparse_flux.append(np.trapezoid(sparse_lumin * sparse_trans, x=sparse_wave))
        dense_flux.append(np.trapezoid(dense_lumin * dense_trans, x=dense_wave))

    np.testing.assert_allclose(sparse_flux, dense_flux, rtol=0.0, atol=0.04)


def test_native_agn_lines_use_5100_scaled_normalization():
    wave = np.linspace(4900.0, 5100.0, 20001)
    line_wave = np.asarray([5000.0])
    line_lumin = np.asarray([2.0])
    line = np.asarray(_line_gaussians(wave, line_wave, line_lumin, 300.0))

    assert wave[np.argmax(line)] == pytest.approx(5000.0, abs=0.05)
    assert np.trapezoid(line, x=wave) == pytest.approx(np.sqrt(2.0) * 5100.0 * line_lumin[0], rel=2.0e-4)


def test_biattenuation_break_is_grahsp_nm_value_converted_to_angstrom():
    wave = np.asarray([5500.0, GRAHSP_BIATTENUATION_BREAK_A, 22000.0])
    curve = np.asarray(_attenuation_curve(wave, -1.2, -3.0, 1.2, GRAHSP_BIATTENUATION_BREAK_A))

    assert GRAHSP_BIATTENUATION_BREAK_A == 11000.0
    assert curve[1] == pytest.approx(1.2)
    assert curve[0] > curve[1] > curve[2]


def test_biattenuation_routes_host_and_agn_extinction_and_dust_budget():
    wave = np.asarray([1000.0, 2000.0, 4000.0])
    host = np.asarray([3.0, 3.0, 3.0])
    agn = np.asarray([5.0, 5.0, 5.0])
    ebv_gal = 0.2
    ebv_agn = 0.3
    gal_att, agn_att, host_absorbed, dust_luminosity = _apply_biattenuation(
        wave,
        host,
        agn,
        ebv_gal,
        ebv_agn,
        -1.2,
        -3.0,
        1.2,
        GRAHSP_BIATTENUATION_BREAK_A,
    )
    curve = np.asarray(_attenuation_curve(wave, -1.2, -3.0, 1.2, GRAHSP_BIATTENUATION_BREAK_A))
    expected_host = host * 10 ** (ebv_gal * curve / -2.5)
    expected_agn = agn * 10 ** ((ebv_gal + ebv_agn) * curve / -2.5)

    assert np.allclose(np.asarray(gal_att), expected_host)
    assert np.allclose(np.asarray(agn_att), expected_agn)
    assert np.allclose(np.asarray(host_absorbed), host - expected_host)
    assert float(dust_luminosity) == pytest.approx(np.trapezoid(host - expected_host, x=wave))


def test_gal_lgmet_to_absolute_z_respects_ssp_metallicity_convention():
    assert float(_gal_lgmet_to_absolute_z(np.log10(0.019), metallicity_coordinate="absolute_log10_z")) == pytest.approx(0.019)
    assert float(_gal_lgmet_to_absolute_z(0.0, metallicity_coordinate="log10_z_over_zsun")) == pytest.approx(0.019)
    assert float(_gal_lgmet_to_absolute_z(-0.3, metallicity_coordinate="log10_z_over_zsun")) == pytest.approx(0.019 * 10.0**-0.3)


@pytest.mark.parametrize("field", ["age_grid_gyr", "logzsol_grid", "imf_type", "zcontinuous", "sfh"])
def test_removed_fsps_generation_fields_are_not_galaxy_runtime_options(field):
    with pytest.raises(TypeError):
        GalaxyConfig(**{field: 1})


@pytest.mark.parametrize("ssp_imf", ["chabrier_2003", "salpeter_1955", "kroupa_2001", "van_dokkum_2008"])
def test_galaxy_accepts_supported_ssp_imf_provenance(ssp_imf):
    GalaxyConfig(ssp_imf=ssp_imf).validate()


def test_default_ssp_imf_matches_public_dsps_fsps_artifact():
    assert GalaxyConfig().ssp_imf == "kroupa_2001"


def test_galaxy_rejects_ambiguous_ssp_provenance():
    with pytest.raises(ValueError, match="ssp_imf"):
        GalaxyConfig(ssp_imf="unknown").validate()
    with pytest.raises(ValueError, match="ssp_metallicity_coordinate"):
        GalaxyConfig(ssp_metallicity_coordinate="guess").validate()


def test_surviving_mass_fraction_uses_declared_ssp_imf():
    ages = np.asarray([-1.0, 0.0, 1.0])
    chabrier = _surviving_fraction_for_imf(ages, "chabrier_2003")
    salpeter = _surviving_fraction_for_imf(ages, "salpeter_1955")

    assert np.all(np.isfinite(chabrier))
    assert np.all(np.isfinite(salpeter))
    assert not np.allclose(chabrier, salpeter)


def test_attenuation_transmitted_fraction_uses_only_direct_light():
    direct_intrinsic = np.asarray([10.0, 10.0, 0.0])
    direct_attenuated = np.asarray([2.0, 8.0, 0.0])
    reemitted_dust_or_torus = np.asarray([100.0, 100.0, 100.0])

    frac = np.asarray(_attenuation_transmitted_fraction(direct_attenuated, direct_intrinsic))
    total_emergent_fraction = np.clip(
        (direct_attenuated + reemitted_dust_or_torus)
        / np.maximum(direct_intrinsic + reemitted_dust_or_torus, 1.0e-30),
        1.0e-4,
        1.0,
    )

    np.testing.assert_allclose(frac[:2], [0.2, 0.8])
    assert frac[2] == pytest.approx(1.0e-4)
    assert np.all(total_emergent_fraction[:2] > frac[:2])


def test_band_transmitted_fraction_is_dimensionless_ratio():
    fraction = np.asarray(_band_transmitted_fraction([2.0, 8.0, 0.0], [10.0, 10.0, 0.0]))
    np.testing.assert_allclose(fraction, [0.2, 0.8, 1.0])


def test_extended_capture_leaves_compact_flux_unchanged_and_scales_extended_flux():
    total = np.asarray([10.0, 20.0, 30.0])
    extended = np.asarray([2.0, 5.0, 10.0])
    capture = np.asarray([0.5, 0.2, 1.0])

    captured = np.asarray(_apply_extended_capture(total, extended, capture))

    np.testing.assert_allclose(captured, np.asarray([9.0, 16.0, 30.0]))


def test_dale2014_host_dust_matches_cigale_v2025_1_reference():
    _DALE2014_CACHE.clear()
    alpha_grid, wave_a, lumin_per_a = _load_vendored_dale2014_templates()

    with np.load("tests/fixtures/cigale_v2025_1_dale2014_reference.npz") as ref:
        assert str(ref["cigale_version"]) == "2025.1"
        assert np.array_equal(alpha_grid, ref["alpha_grid"])
        assert np.allclose(wave_a, ref["wave_a"], rtol=0.0, atol=1.0e-10)
        assert np.allclose(wave_a[ref["wave_indices"]], ref["wave_targets_a"], rtol=0.0, atol=1.0e-10)
        assert np.allclose(
            lumin_per_a[np.ix_(ref["alpha_indices"], ref["wave_indices"])],
            ref["lumin_samples"],
            rtol=2.0e-7,
            atol=0.0,
        )
        assert np.allclose(np.trapezoid(lumin_per_a, x=wave_a, axis=1), ref["integrals"], rtol=2.0e-7, atol=1.0e-12)

    assert np.allclose(np.trapezoid(lumin_per_a, x=wave_a, axis=1), 1.0, rtol=2.0e-7, atol=1.0e-12)
    assert np.all(lumin_per_a[:, wave_a < 20000.0] == 0.0)


def test_host_dust_emission_integrates_to_absorbed_luminosity_on_broad_grid():
    _DALE2014_CACHE.clear()
    alpha_grid, wave_a, lumin_per_a = _load_vendored_dale2014_templates()
    context = SimpleNamespace(
        dust_alpha_grid_jax=np.asarray(alpha_grid),
        dust_lumin_rest_jax=np.asarray(lumin_per_a),
    )

    dust = np.asarray(_host_dust_emission(context, 7.5, 2.0))

    assert np.trapezoid(dust, x=wave_a) == pytest.approx(7.5, rel=2.0e-7)


def test_host_stellar_basis_lnu_to_llambda_units_and_interpolation():
    _HOST_BASIS_CACHE.clear()
    ssp_wave = np.asarray([1000.0, 2000.0, 4000.0])
    ssp_flux = np.asarray([[[1.0, 2.0, 4.0], [0.5, 1.0, 2.0]]])
    ssp_data = SSPData(
        ssp_lgmet=np.asarray([0.0]),
        ssp_lg_age_gyr=np.asarray([-3.0, -1.0]),
        ssp_wave=ssp_wave,
        ssp_flux=ssp_flux,
    )
    rest_wave = np.asarray([1500.0, 3000.0])

    basis = _build_host_basis(rest_wave, ssp_data)
    expected_native = _lnu_lsun_per_hz_to_llambda_w_per_a_np(ssp_wave[None, None, :], ssp_flux)
    expected_rest = np.asarray(
        [
            [
                np.interp(rest_wave, ssp_wave, expected_native[0, 0], left=0.0, right=0.0),
                np.interp(rest_wave, ssp_wave, expected_native[0, 1], left=0.0, right=0.0),
            ]
        ]
    )

    assert np.allclose(basis.rest_llambda, expected_rest, rtol=1.0e-12, atol=0.0)
    assert np.all(basis.n_ly_per_msun == 0.0)
    assert np.all(basis.ly_lum_per_msun == 0.0)
    assert basis.surviving_frac_by_age.shape == ssp_data.ssp_lg_age_gyr.shape


def test_torus_component_wavelengths_are_angstrom_converted_to_micron():
    wave = np.asarray([2000.0, 20000.0, GRAHSP_TORUS_NORM_A, 170000.0])
    torus = np.asarray(
        _torus_component(
            wave,
            fcov=0.2,
            si=0.0,
            cool_lam=17.0,
            cool_width=0.45,
            hot_lam=2.0,
            hot_width=0.2,
            hot_fcov=1.0,
            si_ratio=0.29,
            si_em_lam=9841.0,
            si_abs_lam=14224.0,
            si_em_width=1025.3,
            si_abs_width=1163.5,
            l_agn=1.0,
        )
    )

    assert torus[1] > 100.0 * torus[0]
    assert torus[2] > 100.0 * torus[0]
    assert torus[3] > 100.0 * torus[0]


def test_torus_normalization_scales_with_covering_fraction_and_agn_luminosity():
    wave = np.asarray([GRAHSP_TORUS_NORM_A])
    torus = np.asarray(
        _torus_component(
            wave,
            fcov=0.2,
            si=0.0,
            cool_lam=17.0,
            cool_width=0.45,
            hot_lam=2.0,
            hot_width=0.2,
            hot_fcov=0.1,
            si_ratio=0.29,
            si_em_lam=GRAHSP_SI_EM_LAM_A,
            si_abs_lam=GRAHSP_SI_ABS_LAM_A,
            si_em_width=GRAHSP_SI_EM_WIDTH_A,
            si_abs_width=GRAHSP_SI_ABS_WIDTH_A,
            l_agn=10.0,
        )
    )

    assert torus[0] == pytest.approx(2.5 * 10.0 * 0.2 / GRAHSP_TORUS_NORM_A)


def test_torus_hot_and_cool_components_peak_in_micron_space():
    wave = np.logspace(np.log10(10000.0), np.log10(300000.0), 2000)
    cool_only = np.asarray(
        _torus_component(wave, 0.2, 0.0, 17.0, 0.15, 2.0, 0.1, 0.0, 0.29, GRAHSP_SI_EM_LAM_A, GRAHSP_SI_ABS_LAM_A, GRAHSP_SI_EM_WIDTH_A, GRAHSP_SI_ABS_WIDTH_A, 1.0)
    )
    hot_only = np.asarray(
        _torus_component(wave, 0.2, 0.0, 17.0, 0.15, 2.0, 0.1, 1.0, 0.29, GRAHSP_SI_EM_LAM_A, GRAHSP_SI_ABS_LAM_A, GRAHSP_SI_EM_WIDTH_A, GRAHSP_SI_ABS_WIDTH_A, 1.0)
    ) - cool_only

    assert wave[np.argmax(cool_only)] == pytest.approx(170000.0, rel=0.02)
    assert wave[np.argmax(hot_only)] == pytest.approx(20000.0, rel=0.02)


def test_torus_silicate_features_are_in_mid_ir_angstroms():
    wave = np.asarray([9841.0, GRAHSP_SI_EM_LAM_A, GRAHSP_SI_ABS_LAM_A])
    torus = np.asarray(
        _torus_component(
            wave,
            fcov=0.2,
            si=1.0,
            cool_lam=17.0,
            cool_width=0.45,
            hot_lam=2.0,
            hot_width=0.2,
            hot_fcov=0.0,
            si_ratio=0.29,
            si_em_lam=GRAHSP_SI_EM_LAM_A,
            si_abs_lam=GRAHSP_SI_ABS_LAM_A,
            si_em_width=GRAHSP_SI_EM_WIDTH_A,
            si_abs_width=GRAHSP_SI_ABS_WIDTH_A,
            l_agn=1.0,
        )
    )

    assert torus[1] > torus[0]
    assert torus[1] > torus[2]


def test_torus_silicate_absorption_cannot_make_negative_flux():
    wave = np.linspace(60000.0, 200000.0, 512)
    torus = np.asarray(
        _torus_component(
            wave,
            fcov=0.2,
            si=-100.0,
            cool_lam=17.0,
            cool_width=0.45,
            hot_lam=2.0,
            hot_width=0.2,
            hot_fcov=0.1,
            si_ratio=0.29,
            si_em_lam=GRAHSP_SI_EM_LAM_A,
            si_abs_lam=GRAHSP_SI_ABS_LAM_A,
            si_em_width=GRAHSP_SI_EM_WIDTH_A,
            si_abs_width=GRAHSP_SI_ABS_WIDTH_A,
            l_agn=10.0,
        )
    )

    assert np.all(np.isfinite(torus))
    assert np.all(torus > 0.0)


@pytest.mark.parametrize("si", [-4.0, 0.0, 4.0])
def test_torus_silicate_modulation_has_finite_derivatives(si):
    wave = jnp.linspace(60000.0, 200000.0, 128)

    def integrated_torus(si_value):
        return jnp.sum(
            _torus_component(
                wave,
                fcov=0.2,
                si=si_value,
                cool_lam=17.0,
                cool_width=0.45,
                hot_lam=2.0,
                hot_width=0.2,
                hot_fcov=0.1,
                si_ratio=0.29,
                si_em_lam=GRAHSP_SI_EM_LAM_A,
                si_abs_lam=GRAHSP_SI_ABS_LAM_A,
                si_em_width=GRAHSP_SI_EM_WIDTH_A,
                si_abs_width=GRAHSP_SI_ABS_WIDTH_A,
                l_agn=10.0,
            )
        )

    assert np.isfinite(np.asarray(jax.grad(integrated_torus)(si)))
    assert np.isfinite(np.asarray(jax.grad(jax.grad(integrated_torus))(si)))


def test_feii_velocity_shift_moves_template_feature_by_fractional_wavelength():
    wave = np.linspace(2400.0, 2800.0, 4001)
    template = np.exp(-0.5 * ((wave - 2600.0) / 5.0) ** 2)
    shifted = np.asarray(_feii_component(wave, template, norm=1.0, fwhm_kms=10.0, shift_frac=0.01))
    unshifted = np.asarray(_feii_component(wave, template, norm=1.0, fwhm_kms=10.0, shift_frac=0.0))

    assert wave[np.argmax(unshifted)] == pytest.approx(2600.0, abs=0.5)
    assert wave[np.argmax(shifted)] == pytest.approx(2600.0 * 1.01, abs=1.0)
    assert np.trapezoid(shifted, x=wave) == pytest.approx(np.trapezoid(unshifted, x=wave), rel=0.05)


def test_balmer_continuum_has_3646_angstrom_edge_and_blueward_emission():
    wave = np.linspace(2500.0, 4500.0, 2001)
    balmer = np.asarray(_balmer_continuum_jax(wave, balmer_norm=2.0, balmer_te=15000.0, balmer_tau=1.0, balmer_vel=10.0))

    assert np.nanmax(balmer[wave > 3800.0]) < 1.0e-4 * np.nanmax(balmer)
    assert balmer[np.argmin(np.abs(wave - 3646.0))] > 0.0
    assert np.all(np.isfinite(balmer))


def test_balmer_continuum_planck_factor_uses_grahsp_angstrom_kelvin_constant():
    from jaxsedfit.spectral.balmer import BALMER_EDGE_A, balmer_continuum_unbroadened

    wave = np.linspace(1000.0, 3646.0, 2647)
    # The unbroadened shape; broadening is checked against GRAHSP elsewhere.
    balmer = np.asarray(balmer_continuum_unbroadened(wave, 1.0, 1.0, 15000.0))

    idx_1500 = np.argmin(np.abs(wave - 1500.0))
    idx_2000 = np.argmin(np.abs(wave - 2000.0))
    h_c_per_k_B_angstrom = 1.439e8
    ratio_wave = np.asarray([wave[idx_1500], wave[idx_2000]])
    tau = (ratio_wave / BALMER_EDGE_A) ** 3
    bb = (ratio_wave**-5) / np.expm1(h_c_per_k_B_angstrom / (15000.0 * ratio_wave))
    bb0 = (BALMER_EDGE_A**-5) / np.expm1(h_c_per_k_B_angstrom / (15000.0 * BALMER_EDGE_A))
    expected = (1.0 - np.exp(-tau)) * bb / bb0 / (1.0 - np.exp(-1.0))

    assert balmer[idx_1500] / balmer[idx_2000] == pytest.approx(expected[0] / expected[1], rel=1.0e-6)


def test_redshift_projection_matches_cigale_v2025_1_static_reference():
    """Match CIGALE redshifting.py's wavelength and energy-density scaling."""
    rest_wave = np.asarray([1000.0, 2000.0, 5000.0])
    rest_lum = np.asarray([2.0, 5.0, 11.0])
    obs_wave = np.asarray([3000.0, 6000.0, 15000.0])
    expected = np.asarray([9.431404035075278e-4, 2.3578510087688197e-3, 5.187272219291403e-3])

    obs = np.asarray(
        _redshift_to_obs(
            rest_wave,
            rest_lum,
            obs_wave,
            redshift=2.0,
            luminosity_distance_m=7.5,
        )
    )

    np.testing.assert_allclose(obs, expected, rtol=2.0e-12, atol=0.0)


def test_upper_limit_likelihood_uses_standard_deviation_not_variance():
    limit = np.asarray([1.0])
    model = np.asarray([1.2])
    sigma = np.asarray([0.1])

    chi2 = np.asarray(_chi2_upper_limit(limit, model, sigma**2))

    flux_scale = 1.0e3
    chi2_scaled = np.asarray(_chi2_upper_limit(limit * flux_scale, model * flux_scale, (sigma * flux_scale) ** 2))

    assert chi2_scaled == pytest.approx(chi2, rel=1.0e-12)


def test_photometric_chi2_diagnostics_exclude_upper_limits_and_inactive_bands():
    _, diagnostics = photometric_loglike(
        pred_fluxes=np.asarray([1.2, 1.5, 30.0]),
        obs_fluxes=np.asarray([1.0, 1.0, 2.0]),
        obs_errors=np.asarray([0.1, 0.2, 0.3]),
        upper_limits=np.asarray([False, True, False]),
        data_mask=np.asarray([True, False, False]),
        systematics_width=0.0,
        likelihood_family="student_t",
        student_t_df=5.0,
        agn_component=np.zeros(3),
        agn_bol_lum_w=1.0e38,
        agn_nev=0.1,
        variability_uncertainty=False,
        attenuation_model_uncertainty=False,
        transmitted_fraction=np.ones(3),
        lyman_break_uncertainty=False,
        filter_wavelength=np.asarray([5000.0, 6000.0, 7000.0]),
        redshift=0.1,
        return_diagnostics=True,
    )

    assert float(diagnostics["n_eff"]) == 1.0
    assert float(diagnostics["chi2"]) == pytest.approx(4.0)
    assert float(diagnostics["reduced_chi2"]) == pytest.approx(4.0)


def test_photometric_chi2_diagnostics_use_complete_effective_variance():
    pred = 10.0
    obs = 8.0
    obs_error = 1.0
    agn_component = 3.0
    transmitted_fraction = 0.5
    nebular_component = 2.0
    agn_nev = 0.1
    _, diagnostics = photometric_loglike(
        pred_fluxes=np.asarray([pred]),
        obs_fluxes=np.asarray([obs]),
        obs_errors=np.asarray([obs_error]),
        upper_limits=np.asarray([False]),
        data_mask=np.asarray([True]),
        systematics_width=0.1,
        agn_systematics_width=0.2,
        likelihood_family="student_t",
        student_t_df=5.0,
        agn_component=np.asarray([agn_component]),
        agn_bol_lum_w=1.0e38,
        agn_nev=agn_nev,
        variability_uncertainty=True,
        attenuation_model_uncertainty=True,
        transmitted_fraction=np.asarray([transmitted_fraction]),
        lyman_break_uncertainty=True,
        filter_wavelength=np.asarray([1400.0]),
        redshift=0.0,
        nebular_line_component=np.asarray([nebular_component]),
        local_nebular_line_uncertainty_dex=0.1,
        return_diagnostics=True,
    )

    variability_nev = float(_agn_variability_nev(1.0e38, agn_nev))
    neg_log = -np.log10(transmitted_fraction + 1.0e-4)
    attenuation_fraction = 10.0 ** min(-4.0 + 2.0 * neg_log, -1.0) / transmitted_fraction
    nebular_fraction = np.expm1(np.log(10.0) * 0.1)
    expected_variance = (
        obs_error**2
        + (0.1 * obs) ** 2
        + (0.2 * agn_component) ** 2
        + variability_nev * agn_component**2
        + (attenuation_fraction * pred) ** 2
        + (1.0e8 * pred) ** 2
        + (nebular_fraction * nebular_component) ** 2
    )
    expected_chi2 = (obs - pred) ** 2 / expected_variance

    assert float(diagnostics["n_eff"]) == 1.0
    assert float(diagnostics["chi2"]) == pytest.approx(expected_chi2, rel=1.0e-12)
    assert float(diagnostics["reduced_chi2"]) == pytest.approx(expected_chi2, rel=1.0e-12)


def test_photometric_chi2_diagnostics_return_nan_without_detections():
    _, diagnostics = photometric_loglike(
        pred_fluxes=np.asarray([1.0]),
        obs_fluxes=np.asarray([1.0]),
        obs_errors=np.asarray([0.1]),
        upper_limits=np.asarray([True]),
        data_mask=np.asarray([False]),
        systematics_width=0.0,
        likelihood_family="student_t",
        student_t_df=5.0,
        agn_component=np.zeros(1),
        agn_bol_lum_w=1.0e38,
        agn_nev=0.1,
        variability_uncertainty=False,
        attenuation_model_uncertainty=False,
        transmitted_fraction=np.ones(1),
        lyman_break_uncertainty=False,
        filter_wavelength=np.asarray([5000.0]),
        redshift=0.1,
        return_diagnostics=True,
    )

    assert float(diagnostics["n_eff"]) == 0.0
    assert np.isnan(float(diagnostics["chi2"]))
    assert np.isnan(float(diagnostics["reduced_chi2"]))


def test_upper_limit_uses_configured_sampling_family():
    kwargs = dict(
        pred_fluxes=np.asarray([1.5]),
        obs_fluxes=np.asarray([1.0]),
        obs_errors=np.asarray([0.2]),
        upper_limits=np.asarray([True]),
        data_mask=np.asarray([False]),
        systematics_width=0.0,
        student_t_df=5.0,
        agn_component=np.asarray([0.0]),
        agn_bol_lum_w=1.0e38,
        agn_nev=0.1,
        variability_uncertainty=False,
        attenuation_model_uncertainty=False,
        transmitted_fraction=np.asarray([1.0]),
        lyman_break_uncertainty=False,
        filter_wavelength=np.asarray([5000.0]),
        redshift=0.1,
    )

    gaussian = float(photometric_loglike(**kwargs, likelihood_family="gaussian"))
    student = float(photometric_loglike(**kwargs, likelihood_family="student_t"))
    expected_gaussian = float(
        np.log(np.asarray(dist.Normal(1.5, 0.2).cdf(np.asarray(1.0))))
    )
    expected_student = float(
        np.log(np.asarray(dist.StudentT(5.0, 1.5, 0.2).cdf(np.asarray(1.0))))
    )

    assert gaussian == pytest.approx(expected_gaussian, rel=1.0e-12)
    assert student == pytest.approx(expected_student, rel=1.0e-12)
    assert student > gaussian


def test_student_t_masks_inactive_distribution_inputs_before_evaluation(monkeypatch):
    """Inactive Student-t tails must not contaminate NUTS gradients."""
    original_cdf = dist.StudentT.cdf
    seen = {}

    def _recording_cdf(self, value):
        seen["value"] = value
        seen["loc"] = self.loc
        return original_cdf(self, value)

    monkeypatch.setattr(dist.StudentT, "cdf", _recording_cdf)
    pred_fluxes = jnp.asarray([1.0e-12, 2.0])
    obs_fluxes = jnp.asarray([1.0e6, 1.5])

    def loglike(pred):
        return photometric_loglike(
            pred_fluxes=pred,
            obs_fluxes=obs_fluxes,
            obs_errors=jnp.asarray([1.0e-8, 0.2]),
            upper_limits=jnp.asarray([False, True]),
            data_mask=jnp.asarray([True, False]),
            systematics_width=0.0,
            likelihood_family="student_t",
            student_t_df=5.0,
            agn_component=jnp.zeros(2),
            agn_bol_lum_w=1.0e37,
            agn_nev=0.1,
            variability_uncertainty=False,
            attenuation_model_uncertainty=False,
            transmitted_fraction=jnp.ones(2),
            lyman_break_uncertainty=False,
            filter_wavelength=jnp.asarray([5000.0, 10000.0]),
            redshift=0.5,
        )

    loglike(pred_fluxes)
    seen_value = np.asarray(seen["value"])
    seen_loc = np.asarray(seen["loc"])
    monkeypatch.setattr(dist.StudentT, "cdf", original_cdf)
    gradient = np.asarray(jax.grad(loglike)(pred_fluxes))

    assert seen_value[0] > seen_loc[0]
    assert seen_value[1] == pytest.approx(obs_fluxes[1])
    assert np.all(np.isfinite(gradient))


def test_student_t_detections_do_not_differentiate_masked_extreme_cdf():
    """A detection-only fit must not inherit NaNs from the censored branch."""
    kwargs = _minimal_photometric_loglike_kwargs()
    kwargs["likelihood_family"] = "student_t"

    def loglike(prediction):
        return photometric_loglike(
            pred_fluxes=jnp.asarray([prediction]),
            **kwargs,
        )

    prediction = jnp.asarray(1.0e20, dtype=jnp.float64)
    value, gradient = jax.value_and_grad(loglike)(prediction)
    expected = dist.StudentT(5.0, prediction, 0.1).log_prob(1.0)

    assert value == pytest.approx(float(expected), rel=1.0e-12)
    assert np.isfinite(float(gradient))


def test_lyman_break_uncertainty_threshold_uses_angstroms():
    kwargs = dict(
        pred_fluxes=np.asarray([100.0]),
        obs_fluxes=np.asarray([1.0]),
        obs_errors=np.asarray([0.1]),
        upper_limits=np.asarray([False]),
        data_mask=np.asarray([True]),
        systematics_width=0.0,
        likelihood_family="gaussian",
        student_t_df=5.0,
        agn_component=np.asarray([0.0]),
        agn_bol_lum_w=1.0e38,
        agn_nev=0.1,
        variability_uncertainty=False,
        attenuation_model_uncertainty=False,
        transmitted_fraction=np.asarray([1.0]),
        filter_wavelength=np.asarray([1400.0]),
        redshift=0.0,
    )

    logl_without_uncertainty = float(photometric_loglike(**kwargs, lyman_break_uncertainty=False))
    logl_with_uncertainty = float(photometric_loglike(**kwargs, lyman_break_uncertainty=True))

    assert logl_without_uncertainty < -1.0e5
    assert logl_with_uncertainty > -100.0


def test_local_nebular_line_uncertainty_regularizes_only_line_component():
    kwargs = dict(
        pred_fluxes=np.asarray([10.0]),
        obs_fluxes=np.asarray([5.0]),
        obs_errors=np.asarray([0.1]),
        upper_limits=np.asarray([False]),
        data_mask=np.asarray([True]),
        systematics_width=0.0,
        likelihood_family="gaussian",
        student_t_df=5.0,
        agn_component=np.asarray([0.0]),
        agn_bol_lum_w=1.0e38,
        agn_nev=0.1,
        variability_uncertainty=False,
        attenuation_model_uncertainty=False,
        transmitted_fraction=np.asarray([1.0]),
        lyman_break_uncertainty=False,
        filter_wavelength=np.asarray([5000.0]),
        redshift=0.0,
        nebular_line_component=np.asarray([5.0]),
    )

    exact = float(photometric_loglike(**kwargs, local_nebular_line_uncertainty_dex=0.0))
    regularized = float(photometric_loglike(**kwargs, local_nebular_line_uncertainty_dex=0.3))

    assert exact < -1.0e3
    assert regularized > exact

    no_line_component = float(
        photometric_loglike(
            **{**kwargs, "nebular_line_component": np.asarray([0.0])},
            local_nebular_line_uncertainty_dex=0.3,
        )
    )
    assert no_line_component == pytest.approx(exact)


def test_photometric_systematic_variance_matches_grahsp_error_model():
    kwargs = _minimal_photometric_loglike_kwargs()
    kwargs.update(
        obs_fluxes=np.asarray([8.0]),
        obs_errors=np.asarray([0.5]),
        systematics_width=0.1,
        agn_systematics_width=0.02,
        agn_component=np.asarray([5.0]),
    )
    pred_fluxes = np.asarray([9.0])

    actual = float(photometric_loglike(pred_fluxes=pred_fluxes, **kwargs))
    # GRAHSP (dualsampler.chi2_with_norm): sys_variance = (sys_error * model_fluxes)**2
    sigma = np.sqrt(0.5**2 + (0.1 * 9.0) ** 2 + (0.02 * 5.0) ** 2)
    expected = -0.5 * (((8.0 - 9.0) / sigma) ** 2 + np.log(2.0 * np.pi * sigma**2))

    assert actual == pytest.approx(expected)


def _minimal_photometric_loglike_kwargs():
    return dict(
        obs_fluxes=np.asarray([1.0]),
        obs_errors=np.asarray([0.1]),
        upper_limits=np.asarray([False]),
        data_mask=np.asarray([True]),
        systematics_width=0.0,
        likelihood_family="gaussian",
        student_t_df=5.0,
        agn_component=np.asarray([0.0]),
        agn_bol_lum_w=1.0e38,
        agn_nev=0.1,
        variability_uncertainty=False,
        attenuation_model_uncertainty=False,
        transmitted_fraction=np.asarray([1.0]),
        lyman_break_uncertainty=False,
        filter_wavelength=np.asarray([5000.0]),
        redshift=0.0,
    )


@pytest.mark.parametrize("invalid_prediction", [np.nan, np.inf, -np.inf])
def test_photometric_likelihood_penalizes_nonfinite_active_predictions(invalid_prediction):
    logl = float(
        photometric_loglike(
            pred_fluxes=np.asarray([invalid_prediction]),
            **_minimal_photometric_loglike_kwargs(),
        )
    )

    assert np.isfinite(logl)
    assert logl < -9.0e5


def test_photometric_likelihood_ignores_nonfinite_masked_predictions():
    kwargs = _minimal_photometric_loglike_kwargs()
    kwargs["data_mask"] = np.asarray([False])
    logl = float(photometric_loglike(pred_fluxes=np.asarray([np.nan]), **kwargs))

    assert logl == pytest.approx(0.0)


@pytest.mark.parametrize("invalid_prediction", [np.nan, np.inf, -np.inf])
def test_spectroscopic_likelihood_penalizes_nonfinite_active_predictions(invalid_prediction):
    logl = float(
        spectroscopic_log_likelihood(
            np.asarray([invalid_prediction]),
            np.asarray([1.0]),
            np.asarray([0.1]),
            np.asarray([True]),
            0.0,
            5.0,
        )
    )

    assert np.isfinite(logl)
    assert logl < -9.0e5


def test_spectroscopic_likelihood_ignores_nonfinite_masked_predictions():
    logl = float(
        spectroscopic_log_likelihood(
            np.asarray([np.nan]),
            np.asarray([1.0]),
            np.asarray([0.1]),
            np.asarray([False]),
            0.0,
            5.0,
        )
    )

    assert logl == pytest.approx(0.0)


def test_spectroscopic_chi2_diagnostics_use_mask_and_jitter_variance():
    pred = np.asarray([1.0, 3.0, 4.0])
    _, diagnostics = spectroscopic_log_likelihood(
        pred,
        np.asarray([2.0, 2.0, 9.0]),
        np.asarray([1.0, 1.0, 1.0]),
        np.asarray([True, True, False]),
        (0.5 * pred) ** 2,
        5.0,
        return_diagnostics=True,
    )
    expected_chi2 = 1.0 / (1.0 + 0.5**2) + 1.0 / (1.0 + (0.5 * 3.0) ** 2)

    assert float(diagnostics["n_eff"]) == 2.0
    assert float(diagnostics["chi2"]) == pytest.approx(expected_chi2)
    assert float(diagnostics["reduced_chi2"]) == pytest.approx(expected_chi2 / 2.0)


def test_spectroscopic_chi2_diagnostics_return_nan_without_valid_pixels():
    _, diagnostics = spectroscopic_log_likelihood(
        np.asarray([np.nan]),
        np.asarray([1.0]),
        np.asarray([0.1]),
        np.asarray([False]),
        0.0,
        5.0,
        return_diagnostics=True,
    )

    assert float(diagnostics["n_eff"]) == 0.0
    assert np.isnan(float(diagnostics["chi2"]))
    assert np.isnan(float(diagnostics["reduced_chi2"]))


def test_filter_projection_flat_flambda_to_mjy_units():
    packed = PackedFiltersJax(
        interp_indices=np.asarray([[0, 1, 2]], dtype=np.int32),
        interp_weight=np.asarray([[0.0, 0.0, 0.0]], dtype=float),
        transmission=np.asarray([[1.0, 1.0, 1.0]], dtype=float),
        work_wave=np.asarray([[4000.0, 5000.0, 6000.0]], dtype=float),
        effective_wavelength=np.asarray([5000.0], dtype=float),
        valid_mask=np.asarray([[True, True, True]], dtype=bool),
    )
    obs_flux = np.asarray([2.0e-20, 2.0e-20, 2.0e-20, 2.0e-20])
    projected = np.asarray(_project_filters(obs_flux, packed))
    expected = 1.0e-10 / 299792458.0 * 1.0e29 * 5000.0**2 * 2.0e-20

    assert projected[0] == pytest.approx(expected)


def test_filter_projection_padded_rows_do_not_add_spurious_trapezoid_segment():
    work_wave = np.asarray([[4000.0, 5000.0, 6000.0, 6000.0]], dtype=float)
    transmission = np.asarray([[1.0, 1.0, 0.1, 0.0]], dtype=float)
    valid_mask = np.asarray([[True, True, True, False]], dtype=bool)
    interp_indices = np.asarray([[0, 1, 2, 2]], dtype=np.int32)
    interp_weight = np.zeros_like(work_wave)
    effective_wavelength = np.asarray([5000.0], dtype=float)
    obs_flux = 1.0e-20 * (np.asarray([4000.0, 5000.0, 6000.0, 7000.0]) / 5000.0) ** 2
    packed_jax = PackedFiltersJax(
        interp_indices=interp_indices,
        interp_weight=interp_weight,
        transmission=transmission,
        work_wave=work_wave,
        effective_wavelength=effective_wavelength,
        valid_mask=valid_mask,
    )
    packed_np = PackedFilters(
        interp_indices=interp_indices,
        interp_weight=interp_weight,
        transmission=transmission,
        work_wave=work_wave,
        effective_wavelength=effective_wavelength,
        valid_mask=valid_mask,
    )

    real_wave = work_wave[0, valid_mask[0]]
    real_trans = transmission[0, valid_mask[0]]
    real_flux = obs_flux[: real_wave.size]
    f_lambda = np.trapezoid(real_flux * real_trans, real_wave) / np.trapezoid(real_trans, real_wave)
    expected = 1.0e-10 / 299792458.0 * 1.0e29 * effective_wavelength[0] ** 2 * f_lambda

    projected = np.asarray(_project_filters(obs_flux, packed_jax))
    _, fixed_scalar_matrix = _build_fixed_filter_projection_matrices(
        rest_wave=np.asarray([4000.0, 5000.0, 6000.0, 7000.0]),
        packed_filters=packed_np,
        fixed_igm=np.ones(4),
        luminosity_distance_m=1.0,
        redshift=0.0,
    )
    _, dynamic_scalar_matrix = _build_filter_projection_matrices_for_redshift(
        rest_wave=np.asarray([4000.0, 5000.0, 6000.0, 7000.0]),
        packed_filters=packed_np,
        igm=np.ones(4),
        luminosity_distance_m=1.0,
        redshift=0.0,
    )

    assert projected[0] == pytest.approx(expected)
    assert (fixed_scalar_matrix @ obs_flux)[0] == pytest.approx(expected)
    assert (dynamic_scalar_matrix @ obs_flux)[0] == pytest.approx(expected)


def test_ukidss_dr11plus_vendored_filters_load_in_angstroms():
    expected_ranges = {
        "ukirt.wfcam.Y": (9000.0, 12000.0),
        "ukirt.wfcam.J": (11000.0, 14000.0),
        "ukirt.wfcam.H": (14000.0, 19000.0),
        "ukirt.wfcam.K": (19000.0, 25000.0),
    }
    for name, (lo, hi) in expected_ranges.items():
        curve = load_filter_curve(name)
        wave = np.asarray(curve.wave, dtype=float)
        trans = np.asarray(curve.transmission, dtype=float)
        assert wave.ndim == 1
        assert wave.size == trans.size
        assert lo < wave[np.argmax(trans)] < hi
        assert np.nanmax(trans) > 0.0


def test_bandwagon_vhs_and_ukidss_aliases_load_survey_specific_filters():
    aliases = {
        "Y_vhs": "paranal.vircam.Y",
        "J_vhs": "paranal.vircam.J",
        "H_vhs": "paranal.vircam.H",
        "Ks_vhs": "paranal.vircam.Ks",
        "Y_ukidss": "ukirt.wfcam.Y",
        "J_ukidss": "ukirt.wfcam.J",
        "H_ukidss": "ukirt.wfcam.H",
        "K_ukidss": "ukirt.wfcam.K",
    }
    for alias, canonical in aliases.items():
        alias_curve = load_filter_curve(alias)
        canonical_curve = load_filter_curve(canonical)
        assert alias_curve.name == alias
        assert np.array_equal(alias_curve.wave, canonical_curve.wave)
        assert np.array_equal(alias_curve.transmission, canonical_curve.transmission)


def test_legacy_filter_aliases_resolve_to_vendored_curves():
    cfg = FitConfig(
        observation=Observation(object_id="obj", redshift=0.1),
        photometry=PhotometryData(
            filter_names=["u_sdss", "J_2mass", "W1"],
            fluxes=[1.0, 1.0, 1.0],
            errors=[0.1, 0.1, 0.1],
        ),
        filters=FilterSet(),
        galaxy=GalaxyConfig(dsps_ssp_fn="fake.h5"),
        inference=InferenceConfig(map_steps=2),
    )

    curves = _load_filter_responses(cfg)

    assert [curve.name for curve in curves] == ["u_sdss", "J_2mass", "W1"]
    for curve in curves:
        wave = np.asarray(curve.wave, dtype=float)
        trans = np.asarray(curve.transmission, dtype=float)
        assert wave.ndim == 1
        assert wave.size == trans.size
        assert wave.size > 3
        assert np.nanmax(trans) > 0.0
        assert np.isfinite(curve.effective_wavelength)


def test_build_context_with_inline_templates(monkeypatch):
    class _SSPData:
        ssp_lgmet = np.array([-1.0, 0.0])
        ssp_lg_age_gyr = np.array([-1.0, 0.0])
        ssp_wave = np.array([900.0, 2000.0, 5000.0, 10000.0])
        ssp_flux = np.ones((2, 2, 4))

    monkeypatch.setattr("jaxsedfit.context.ssp._load_ssp_templates", lambda fn: _SSPData())

    cfg = FitConfig(
        observation=Observation(object_id="obj", redshift=0.1),
        photometry=PhotometryData(filter_names=["f1"], fluxes=[1.0], errors=[0.1]),
        filters=FilterSet(curves=[FilterCurve(name="f1", wave=[1000.0, 2000.0, 3000.0], transmission=[0.0, 1.0, 0.0])]),
        galaxy=GalaxyConfig(dsps_ssp_fn="fake.h5", n_wave=64),
        agn=AGNConfig(
            feii_template=FeIITemplate(name="fe", wave=[1000.0, 2000.0], lumin=[1.0, 0.5], wavelength_unit="angstrom"),
            emission_line_template=EmissionLineTemplate(
                wave=[121.6, 486.1],
                lumin_blagn=[1.0, 0.5],
                lumin_sy2=[0.2, 0.1],
                lumin_liner=[0.1, 0.05],
                wavelength_unit="nm",
            ),
        ),
        likelihood=LikelihoodConfig(),
        spectroscopy=SpectroscopyData(
            wave_obs=[3500.0, 4500.0, 5500.0],
            fluxes=[0.1, 0.2, 0.15],
            errors=[0.01, 0.02, 0.015],
            mask=[True, False, True],
            instrument="test",
        ),
        inference=InferenceConfig(map_steps=2),
    )
    context = build_model_context(cfg)
    assert context.ssp_data.ssp_flux.shape == (2, 2, 4)
    assert context.gal_t_table.shape == (cfg.galaxy.sfh_n_steps,)
    assert context.t_obs_gyr > 0.0
    assert len(context.filters) == 1
    assert context.filters[0].name == "f1"
    assert context.templates.feii_wave.shape[0] == 2
    np.testing.assert_allclose(context.templates.line_wave, [1216.0, 4861.0])
    assert context.templates.dust_alpha_grid.size > 0
    assert context.templates.dust_wave.size > 0
    assert context.templates.dust_lumin.ndim == 2
    assert context.spec_wave_obs.tolist() == [3500.0, 4500.0, 5500.0]
    assert context.spec_mask.tolist() == [True, False, True]
    assert context.spec_spectrum_index.tolist() == [0, 0, 0]
    assert context.spec_instruments == ("test",)


def test_build_context_sanitizes_masked_invalid_spectral_wavelengths(monkeypatch):
    class _SSPData:
        ssp_lgmet = np.array([-1.0, 0.0])
        ssp_lg_age_gyr = np.array([-1.0, 0.0])
        ssp_wave = np.array([900.0, 2000.0, 5000.0, 10000.0])
        ssp_flux = np.ones((2, 2, 4))

    monkeypatch.setattr("jaxsedfit.context.ssp._load_ssp_templates", lambda fn: _SSPData())
    cfg = FitConfig(
        observation=Observation(object_id="invalid-wave", redshift=0.1),
        photometry=PhotometryData(
            filter_names=["f1"],
            fluxes=[1.0],
            errors=[0.1],
        ),
        filters=FilterSet(
            curves=[
                FilterCurve(
                    name="f1",
                    wave=[1000.0, 2000.0, 3000.0],
                    transmission=[0.0, 1.0, 0.0],
                )
            ]
        ),
        galaxy=GalaxyConfig(dsps_ssp_fn="fake.h5", n_wave=64),
        agn=AGNConfig(),
        likelihood=LikelihoodConfig(),
        spectroscopy=SpectroscopyData(
            wave_obs=[3500.0, np.nan, -1.0],
            fluxes=[0.1, 0.2, 0.3],
            errors=[0.01, 0.02, 0.03],
            instrument="test",
        ),
        inference=InferenceConfig(map_steps=2),
    )

    context = build_model_context(cfg)

    assert np.all(np.isfinite(context.spec_wave_obs))
    assert np.all(context.spec_wave_obs > 0.0)
    assert np.all(np.diff(context.spec_wave_obs) >= 0.0)
    assert context.spec_mask.tolist() == [True, False, False]


def test_mw_dereddening_applies_to_photometry_and_spectra(monkeypatch):
    class _SSPData:
        ssp_lgmet = np.array([-1.0, 0.0])
        ssp_lg_age_gyr = np.array([-1.0, 0.0])
        ssp_wave = np.array([900.0, 2000.0, 5000.0, 10000.0])
        ssp_flux = np.ones((2, 2, 4))

    monkeypatch.setattr("jaxsedfit.context.ssp._load_ssp_templates", lambda fn: _SSPData())
    monkeypatch.setattr("jaxsedfit.context.bandpasses._get_sfd_query", lambda: (lambda coord: 0.1))
    monkeypatch.setattr("jaxsedfit.context.build._get_sfd_query", lambda: (lambda coord: 0.1))

    filt_wave = np.asarray([1000.0, 2000.0, 3000.0])
    filt_trans = np.asarray([0.0, 1.0, 0.0])
    spec_wave = np.asarray([3500.0, 4500.0, 5500.0])
    spec_flux = np.asarray([0.1, 0.2, 0.15])
    spec_err = np.asarray([0.01, 0.02, 0.015])
    cfg = FitConfig(
        observation=Observation(
            object_id="obj",
            redshift=0.1,
            ra=180.0,
            dec=0.0,
            apply_mw_deredden=True,
        ),
        photometry=PhotometryData(filter_names=["f1"], fluxes=[1.0], errors=[0.1]),
        filters=FilterSet(curves=[FilterCurve(name="f1", wave=filt_wave, transmission=filt_trans)]),
        galaxy=GalaxyConfig(dsps_ssp_fn="fake.h5", n_wave=64),
        agn=AGNConfig(),
        likelihood=LikelihoodConfig(),
        spectroscopy=SpectroscopyData(
            wave_obs=spec_wave,
            fluxes=spec_flux,
            errors=spec_err,
            instrument="test",
        ),
        inference=InferenceConfig(map_steps=2),
    )

    context = build_model_context(cfg)

    loaded_filter = context.filters[0]
    band_factor = _mw_band_attenuation_factor(loaded_filter.work_wave, loaded_filter.transmission, 0.1)
    spec_factors = _mw_pixel_attenuation_factor(spec_wave, 0.1)
    assert context.mw_ebv == pytest.approx(0.1)
    np.testing.assert_allclose(context.fluxes, np.asarray([1.0]) / band_factor)
    np.testing.assert_allclose(context.errors, np.asarray([0.1]) / band_factor)
    np.testing.assert_allclose(context.spec_fluxes, spec_flux / spec_factors)
    np.testing.assert_allclose(context.spec_errors, spec_err / spec_factors)


def test_context_accepts_multiple_spectra(monkeypatch):
    class _SSPData:
        ssp_lgmet = np.array([-2.0, -1.0, -0.3, 0.0])
        ssp_lg_age_gyr = np.array([-3.0, -2.0, -1.0, 0.0])
        ssp_wave = np.array([100.0, 500.0, 900.0, 2000.0, 5000.0, 10000.0])
        ssp_flux = np.ones((4, 4, 6))

    monkeypatch.setattr("jaxsedfit.context.ssp._load_ssp_templates", lambda fn: _SSPData())

    cfg = FitConfig(
        observation=Observation(object_id="obj", redshift=0.1),
        photometry=PhotometryData(
            filter_names=["f1"],
            fluxes=[1.0],
            errors=[0.1],
            aperture_diameter_arcsec=[2.0],
        ),
        filters=FilterSet(curves=[FilterCurve(name="f1", wave=[1000.0, 2000.0, 3000.0], transmission=[0.0, 1.0, 0.0])]),
        galaxy=GalaxyConfig(dsps_ssp_fn="fake.h5", n_wave=64),
        agn=AGNConfig(),
        likelihood=LikelihoodConfig(use_host_capture_model=True),
        spectroscopy=[
            SpectroscopyData(
                wave_obs=[5000.0, 4000.0],
                fluxes=[0.2, 0.1],
                errors=[0.02, 0.01],
                instrument="sdss",
                aperture_diameter_arcsec=3.0,
            ),
            SpectroscopyData(
                wave_obs=[7000.0],
                fluxes=[0.3],
                errors=[0.03],
                instrument="desi",
                psf_fwhm_arcsec=1.5,
            ),
        ],
        inference=InferenceConfig(map_steps=2),
    )

    context = build_model_context(cfg)

    assert context.spec_wave_obs.tolist() == [4000.0, 5000.0, 7000.0]
    assert context.spec_spectrum_index.tolist() == [0, 0, 1]
    np.testing.assert_allclose(
        context.spec_effective_spatial_scale_arcsec,
        [1.5, np.sqrt(2.0) * 1.5 / 2.354820045],
    )
    assert context.spec_aperture_diameter_arcsec.tolist()[0] == 3.0
    assert np.isnan(context.spec_aperture_diameter_arcsec.tolist()[1])
    assert context.spec_instruments == ("sdss", "desi")


def test_spectral_model_options_use_agn_section():
    cfg = fit_config_from_mapping(
        {
            "observation": {"object_id": "obj", "redshift": 0.1},
            "photometry": {"filter_names": ["f1"], "fluxes": [1.0], "errors": [0.1]},
            "agn": {
                "fit_lines": False,
                "fit_feii": True,
                "fit_balmer_continuum": True,
                "line_flux_scale_mjy": 0.1,
            },
        }
    ).agn

    assert cfg.fit_lines is False
    assert cfg.fit_feii is True
    assert cfg.fit_balmer_continuum is True
    assert cfg.line_flux_scale_mjy == 0.1


def test_fixed_narrow_width_component_reports_tied_width():
    from jaxsedfit.spectral.components import SpectralComponentConfig, evaluate_joint_spectral_components

    cfg = SpectralComponentConfig(
        use_lines=True,
        tied_lines=False,
        line_centers_rest=[5000.0],
        line_names=["OIII5007c"],
        fixed_narrow_fwhm_kms=321.0,
        fixed_narrow_amp_scale=2.5,
    )
    tr = trace(seed(evaluate_joint_spectral_components, jax.random.PRNGKey(1))).get_trace(
        np.asarray([4995.0, 5000.0, 5005.0]),
        0.0,
        np.ones(3),
        config=cfg,
    )

    assert tr["spectral_line_narrow_fwhm_kms"]["value"] == pytest.approx(321.0)
    assert tr["spectral_line_narrow_amp_scale"]["value"] == pytest.approx(2.5)


def test_spectral_engine_does_not_fix_narrow_width_without_explicit_override(monkeypatch):
    from jaxsedfit.spectral import api as spectroscopy
    captured = {}

    def fake_evaluate_joint_spectral_components(wave_obs, redshift, continuum_mjy, *, config, **kwargs):
        captured["config"] = config
        captured["feature_amplitude_scale"] = kwargs["feature_amplitude_scale"]
        zeros = np.zeros_like(np.asarray(wave_obs, dtype=float))
        return {
            "total": np.asarray(continuum_mjy, dtype=float),
            "continuum": np.asarray(continuum_mjy, dtype=float),
            "lines": zeros,
            "line_broad": zeros,
            "line_narrow": zeros,
            "feii": zeros,
            "balmer": zeros,
        }

    monkeypatch.setattr(
        spectroscopy,
        "evaluate_joint_spectral_components",
        fake_evaluate_joint_spectral_components,
    )
    cfg = FitConfig(
        observation=Observation(redshift=1.0e-4),
        photometry=PhotometryData(filter_names=["f1"], fluxes=[1.0], errors=[0.1]),
        agn=AGNConfig(tied_lines=False),
    )
    wave = np.asarray([4995.0, 5000.0, 5005.0], dtype=float)
    out = _evaluate_spectral_components(
        wave,
        0.0,
        np.ones_like(wave),
        cfg,
        {"line": {"table": []}},
        wave,
        np.zeros_like(wave),
        feature_amplitude_scale=2.0,
    )

    assert np.allclose(out["total"], 1.0)
    assert captured["config"].fixed_narrow_fwhm_kms is None
    assert captured["config"].fixed_narrow_amp_scale is None
    assert captured["config"].narrow_fwhm_kms_default == pytest.approx(500.0)
    assert captured["feature_amplitude_scale"] == pytest.approx(2.0)


def test_spectral_engine_can_disable_only_bal_custom_components(monkeypatch):
    from jaxsedfit.spectral import api as spectroscopy
    captured = {}

    def fake_evaluate_joint_spectral_components(wave_obs, redshift, continuum_mjy, *, config, **kwargs):
        captured["config"] = config
        zeros = np.zeros_like(np.asarray(wave_obs, dtype=float))
        return {
            "total": np.asarray(continuum_mjy, dtype=float),
            "continuum": np.asarray(continuum_mjy, dtype=float),
            "lines": zeros,
            "line_broad": zeros,
            "line_narrow": zeros,
            "feii": zeros,
            "balmer": zeros,
        }

    monkeypatch.setattr(
        spectroscopy,
        "evaluate_joint_spectral_components",
        fake_evaluate_joint_spectral_components,
    )
    bal = make_custom_component(
        "bal_civ",
        {"tau_peak": dist.Delta(1.0)},
        lambda wave, params, metadata: jnp.ones_like(wave) * params["tau_peak"],
        metadata={"component_type": "bal_absorption"},
    )
    additive = make_custom_component(
        "additive",
        {"amplitude": dist.Delta(1.0)},
        lambda wave, params, metadata: jnp.ones_like(wave) * params["amplitude"],
    )
    cfg = FitConfig(
        observation=Observation(redshift=1.0e-4),
        photometry=PhotometryData(filter_names=["f1"], fluxes=[1.0], errors=[0.1]),
        agn=AGNConfig(
            fit_lines=False,
            custom_components=(bal, additive),
        ),
    )
    wave = np.asarray([4995.0, 5000.0, 5005.0], dtype=float)

    _evaluate_spectral_components(
        wave,
        0.0,
        np.ones_like(wave),
        cfg,
        {"line": {"table": []}},
        wave,
        np.zeros_like(wave),
        include_bal_components=False,
    )

    assert [component.name for component in captured["config"].custom_components] == [
        "additive"
    ]


def test_fit_config_mapping_coerces_agn_template_config():
    cfg = fit_config_from_mapping(
        {
            "observation": {"object_id": "obj", "redshift": 0.1},
            "photometry": {"filter_names": ["f1"], "fluxes": [1.0], "errors": [0.1]},
            "agn": {
                "fit_feii_broadening": True,
                "fit_balmer_continuum": True,
                "feii_template": {"name": "custom"},
            },
        }
    )

    assert cfg.agn.fit_feii_broadening is True
    assert cfg.agn.fit_balmer_continuum is True
    assert cfg.agn.feii_template.name == "custom"


def test_fit_config_mapping_rejects_legacy_agn_defaults():
    with pytest.raises(TypeError, match="broad_line_width_kms_default"):
        fit_config_from_mapping(
            {
                "observation": {"object_id": "obj", "redshift": 0.1},
                "photometry": {"filter_names": ["f1"], "fluxes": [1.0], "errors": [0.1]},
                "agn": {"broad_line_width_kms_default": 4000.0},
            }
        )


def test_fit_config_mapping_rejects_flat_prior_config():
    with pytest.raises(TypeError, match="log_stellar_mass"):
        fit_config_from_mapping(
            {
                "observation": {"object_id": "obj", "redshift": 0.1},
                "photometry": {"filter_names": ["f1"], "fluxes": [1.0], "errors": [0.1]},
                "prior_config": {"log_stellar_mass": {"loc": 10.0, "scale": 1.0}},
            }
        )


def test_joint_spectral_model_builds_flux_scaled_smart_priors(monkeypatch):
    from jaxsedfit.spectral import config as spectral_config

    class _SSPData:
        ssp_lgmet = np.array([-1.0, 0.0])
        ssp_lg_age_gyr = np.array([-1.0, 0.0])
        ssp_wave = np.array([900.0, 2000.0, 5000.0, 10000.0])
        ssp_flux = np.ones((2, 2, 4))

    monkeypatch.setattr("jaxsedfit.context.ssp._load_ssp_templates", lambda fn: _SSPData())

    cfg = FitConfig(
        observation=Observation(object_id="obj", redshift=0.1),
        photometry=PhotometryData(filter_names=["f1"], fluxes=[1.0], errors=[0.1]),
        filters=FilterSet(curves=[FilterCurve(name="f1", wave=[1000.0, 2000.0, 3000.0], transmission=[0.0, 1.0, 0.0])]),
        galaxy=GalaxyConfig(dsps_ssp_fn="fake.h5", n_wave=64, fit_host=False),
        agn=AGNConfig(),
        spectroscopy=SpectroscopyData(
            wave_obs=[5000.0, 5100.0, 5200.0],
            fluxes=[2.0, 4.0, 100.0],
            errors=[0.1, 0.1, 0.1],
            mask=[True, True, False],
            instrument="sdss",
        ),
        inference=InferenceConfig(map_steps=2),
    )

    context = build_model_context(cfg)

    prior = context.spectral_prior_config
    assert prior is not None
    if hasattr(prior, "to_mapping"):
        prior = prior.to_mapping()
    expected = spectral_config.PriorConfig.from_spectrum(
        flux=np.asarray([2.0, 4.0]),
        redshift=0.1,
    ).to_mapping()
    assert float(prior["cont_norm"].loc) == pytest.approx(float(expected["cont_norm"].loc))
    line_table = prior["line"]["table"]
    assert line_table
    assert min(float(row["minsca"]) for row in line_table) >= 3.0e-4


def test_context_builds_spectrum_resolution_host_basis(monkeypatch):
    class _SSPData:
        ssp_lgmet = np.array([-1.0, 0.0])
        ssp_lg_age_gyr = np.array([-1.0, 0.0])
        ssp_wave = np.array([900.0, 2000.0, 5000.0, 10000.0])
        ssp_flux = np.ones((2, 2, 4))

    monkeypatch.setattr("jaxsedfit.context.ssp._load_ssp_templates", lambda fn: _SSPData())

    cfg = FitConfig(
        observation=Observation(object_id="obj", redshift=0.1),
        photometry=PhotometryData(filter_names=["f1"], fluxes=[1.0], errors=[0.1]),
        filters=FilterSet(curves=[FilterCurve(name="f1", wave=[1000.0, 2000.0, 3000.0], transmission=[0.0, 1.0, 0.0])]),
        galaxy=GalaxyConfig(dsps_ssp_fn="fake.h5", n_wave=16, fit_host=True),
        agn=AGNConfig(use_smart_line_priors=False),
        spectroscopy=SpectroscopyData(
            wave_obs=[5000.0, 5100.0, 5200.0],
            fluxes=[2.0, 4.0, 5.0],
            errors=[0.1, 0.1, 0.1],
            instrument="sdss",
        ),
        inference=InferenceConfig(map_steps=2),
    )

    context = build_model_context(cfg)

    assert context.spec_host_basis_jax is not None
    assert np.asarray(context.spec_rest_wave_jax).tolist() == pytest.approx(np.asarray(cfg.spectroscopy.wave_obs) / 1.1)
    assert context.spec_host_basis_jax.rest_llambda.shape[-1] == len(cfg.spectroscopy.wave_obs)
    assert context.host_basis_jax.rest_llambda.dtype == context.spec_host_basis_jax.rest_llambda.dtype == jnp.float64


def test_context_builds_spectrum_host_basis(monkeypatch):
    class _SSPData:
        ssp_lgmet = np.array([-1.0, 0.0])
        ssp_lg_age_gyr = np.array([-1.0, 0.0])
        ssp_wave = np.array([900.0, 2000.0, 5000.0, 10000.0])
        ssp_flux = np.ones((2, 2, 4))

    monkeypatch.setattr("jaxsedfit.context.ssp._load_ssp_templates", lambda fn: _SSPData())

    cfg = FitConfig(
        observation=Observation(object_id="obj", redshift=0.1),
        photometry=PhotometryData(filter_names=["f1"], fluxes=[1.0], errors=[0.1]),
        filters=FilterSet(curves=[FilterCurve(name="f1", wave=[1000.0, 2000.0, 3000.0], transmission=[0.0, 1.0, 0.0])]),
        galaxy=GalaxyConfig(dsps_ssp_fn="fake.h5", n_wave=16, fit_host=True),
        agn=AGNConfig(),
        spectroscopy=SpectroscopyData(
            wave_obs=[5000.0, 5100.0, 5200.0],
            fluxes=[2.0, 4.0, 5.0],
            errors=[0.1, 0.1, 0.1],
            instrument="sdss",
        ),
        inference=InferenceConfig(map_steps=2),
    )

    context = build_model_context(cfg)

    assert context.spec_host_basis_jax is not None
    assert np.asarray(context.spec_rest_wave_jax).size == 3


def test_spectral_spectrum_resolution_host_basis_uses_host_kinematics(monkeypatch):
    class _SSPData:
        ssp_lgmet = np.array([-2.0, -1.0, -0.3, 0.0])
        ssp_lg_age_gyr = np.array([-3.0, -2.0, -1.0, 0.0])
        ssp_wave = np.array([100.0, 500.0, 900.0, 2000.0, 5000.0, 10000.0])
        ssp_flux = np.ones((4, 4, 6))

    broadened_grids = []

    def _identity_broaden(lnwave, spectrum, v_kms, sigma_kms):
        broadened_grids.append(np.asarray(lnwave).size)
        return spectrum

    monkeypatch.setattr("jaxsedfit.context.ssp._SSP_DATA_CACHE", {})
    monkeypatch.setattr("jaxsedfit.context.ssp._HOST_BASIS_CACHE", {})
    monkeypatch.setattr("jaxsedfit.context.ssp._load_ssp_templates", lambda fn: _SSPData())
    monkeypatch.setattr("jaxsedfit.model.agn._shift_and_broaden_single_spectrum_lnlam", _identity_broaden)
    monkeypatch.setattr("jaxsedfit.model.joint_spectrum._shift_and_broaden_single_spectrum_lnlam", _identity_broaden)
    monkeypatch.setattr("jaxsedfit.model.sed._shift_and_broaden_single_spectrum_lnlam", _identity_broaden)

    cfg = FitConfig(
        observation=Observation(object_id="obj", redshift=0.1),
        photometry=PhotometryData(filter_names=["f1"], fluxes=[1.0], errors=[0.1]),
        filters=FilterSet(curves=[FilterCurve(name="f1", wave=[1000.0, 2000.0, 3000.0], transmission=[0.0, 1.0, 0.0])]),
        galaxy=GalaxyConfig(
            dsps_ssp_fn="fake.h5",
            n_wave=16,
            fit_host=True,
            fit_host_kinematics=True,
        ),
        agn=AGNConfig(fit_agn=False, fit_lines=False),
        nebular=NebularConfig(enabled=False),
        likelihood=LikelihoodConfig(
            variability_uncertainty=False,
            fit_spectrum_scale=False,
        ),
        spectroscopy=SpectroscopyData(
            wave_obs=[5000.0, 5001.0, 5002.0],
            fluxes=[2.0, 4.0, 5.0],
            errors=[0.1, 0.1, 0.1],
            instrument="sdss",
            resolving_power=2000.0,
        ),
        inference=InferenceConfig(map_steps=2),
        prior_config=PriorConfig(stellar_mass=dist.Normal(8.0, 1.0e-6)),
    )
    context = build_model_context(cfg)

    tr = trace(
        substitute(
            seed(grahsp_photometric_model, jax.random.PRNGKey(3)),
            data={
                "gal_v_kms": np.array(0.0),
                "gal_sigma_kms": np.array(120.0),
                "log_ebv_gal": np.array(np.log(1.0e-12)),
                "dust_alpha": np.array(2.0),
            },
        )
    ).get_trace(context, include_components=False)

    assert context.spec_host_basis_jax is not None
    # Host kinematics belong on the dense spectral basis only. Applying them a
    # second time on the coarse global SED grid produces Fourier ringing.
    assert broadened_grids == [len(cfg.spectroscopy.wave_obs)]
    assert np.asarray(tr["pred_spectrum_fluxes"]["value"]).shape == (3,)
    diagnostic_names = {
        "sed_chi2",
        "sed_n_eff",
        "sed_reduced_chi2",
        "spectroscopy_chi2",
        "spectroscopy_n_eff",
        "spectroscopy_reduced_chi2",
        "joint_chi2",
        "joint_n_eff",
        "joint_reduced_chi2",
    }
    assert diagnostic_names <= set(tr)
    assert float(np.asarray(tr["sed_n_eff"]["value"])) == 1.0
    assert "spectroscopy_likelihood_weight" not in tr
    # Every unmasked spectral pixel counts fully, regardless of resolving power.
    expected_spectral_n_eff = 3.0
    expected_joint_n_eff = 1.0 + expected_spectral_n_eff
    assert float(np.asarray(tr["spectroscopy_n_eff"]["value"])) == pytest.approx(
        expected_spectral_n_eff
    )
    assert float(np.asarray(tr["joint_n_eff"]["value"])) == pytest.approx(
        expected_joint_n_eff
    )
    assert float(np.asarray(tr["joint_chi2"]["value"])) == pytest.approx(
        float(np.asarray(tr["sed_chi2"]["value"]))
        + float(np.asarray(tr["spectroscopy_chi2"]["value"]))
    )
    assert float(np.asarray(tr["joint_reduced_chi2"]["value"])) == pytest.approx(
        float(np.asarray(tr["joint_chi2"]["value"])) / expected_joint_n_eff
    )


def test_spectral_engine_keeps_nebular_width_fixed_without_nebular_prior(monkeypatch):
    class _SSPData:
        ssp_lgmet = np.array([-1.0, 0.0])
        ssp_lg_age_gyr = np.array([-1.0, 0.0])
        ssp_wave = np.array([900.0, 2000.0, 5000.0, 10000.0])
        ssp_flux = np.ones((2, 2, 4))

    monkeypatch.setattr("jaxsedfit.context.ssp._load_ssp_templates", lambda fn: _SSPData())

    cfg = FitConfig(
        observation=Observation(object_id="obj", redshift=1.0e-4),
        photometry=PhotometryData(filter_names=["f1"], fluxes=[1.0], errors=[0.1]),
        filters=FilterSet(curves=[FilterCurve(name="f1", wave=[1000.0, 2000.0, 3000.0], transmission=[0.0, 1.0, 0.0])]),
        galaxy=GalaxyConfig(dsps_ssp_fn="fake.h5", n_wave=64, fit_host=True),
        agn=AGNConfig(
            feii_template=FeIITemplate(name="fe", wave=[1000.0, 2000.0], lumin=[0.0, 0.0], wavelength_unit="angstrom"),
            emission_line_template=EmissionLineTemplate(
                wave=[5000.0],
                lumin_blagn=[0.0],
                lumin_sy2=[0.0],
                lumin_liner=[0.0],
                wavelength_unit="angstrom",
            ),
        ),
        nebular=NebularConfig(enabled=True, zgas=0.02),
        likelihood=LikelihoodConfig(
            variability_uncertainty=False,
        ),
        spectroscopy=SpectroscopyData(
            wave_obs=[4995.0, 5000.0, 5005.0],
            fluxes=[0.1, 0.12, 0.11],
            errors=[0.02, 0.02, 0.02],
            instrument="sdss",
        ),
        inference=InferenceConfig(map_steps=2),
    )
    context = build_model_context(cfg)

    assert context.fixed_nebular_line_profile_jax is not None
    assert context.nebular_rest_templates_jax.line_profile_per_photon is not None


def test_jaxsedfit_model_can_call_spectral_engine(monkeypatch):
    class _SSPData:
        ssp_lgmet = np.array([-1.0, 0.0])
        ssp_lg_age_gyr = np.array([-1.0, 0.0])
        ssp_wave = np.array([900.0, 2000.0, 5000.0, 10000.0])
        ssp_flux = np.ones((2, 2, 4))

    monkeypatch.setattr("jaxsedfit.context.ssp._load_ssp_templates", lambda fn: _SSPData())

    cfg = FitConfig(
        observation=Observation(object_id="obj", redshift=0.1),
        photometry=PhotometryData(
            filter_names=["f1"],
            fluxes=[1.0],
            errors=[0.1],
            aperture_diameter_arcsec=[2.0],
        ),
        filters=FilterSet(curves=[FilterCurve(name="f1", wave=[1000.0, 2000.0, 3000.0], transmission=[0.0, 1.0, 0.0])]),
        galaxy=GalaxyConfig(dsps_ssp_fn="fake.h5", n_wave=64, fit_host=False),
        agn=AGNConfig(
            feii_template=FeIITemplate(name="fe", wave=[1000.0, 2000.0], lumin=[0.0, 0.0], wavelength_unit="angstrom"),
            emission_line_template=EmissionLineTemplate(
                wave=[486.1],
                lumin_blagn=[0.0],
                lumin_sy2=[0.0],
                lumin_liner=[0.0],
                wavelength_unit="angstrom",
            ),
        ),
        likelihood=LikelihoodConfig(
            use_host_capture_model=True,
            variability_uncertainty=False,
            fit_spectrum_scale=False,
        ),
        spectroscopy=SpectroscopyData(
            wave_obs=[5200.0, 5400.0, 5600.0],
            fluxes=[0.1, 0.12, 0.11],
            errors=[0.02, 0.02, 0.02],
            instrument="sdss",
            aperture_diameter_arcsec=3.0,
        ),
        inference=InferenceConfig(map_steps=2),
    )
    context = build_model_context(cfg)

    params = {
        "log_agn_amp": np.array(30.0),
        "uv_slope": np.array(0.0),
        "pl_slope": np.array(-1.0),
        "pl_bend_loc": np.array(GRAHSP_PL_BEND_LOC_A),
        "pl_bend_width": np.array(GRAHSP_PL_BEND_WIDTH),
        "pl_cutoff": np.array(GRAHSP_PL_CUTOFF_A),
        "fcov": np.array(0.1),
        "si": np.array(0.0),
        "cool_lam": np.array(17.0),
        "cool_width": np.array(0.45),
        "hot_lam": np.array(2.0),
        "hot_width": np.array(0.5),
        "log_hot_fcov": np.array(np.log(0.1)),
        "broad_lines_strength": np.array(1.0),
        "narrow_lines_strength": np.array(1.0),
        "log_broad_line_width_kms": np.array(np.log(3000.0)),
        "log_narrow_line_width_kms": np.array(np.log(500.0)),
        "feii_norm": np.array(1.0),
        "feii_fwhm": np.array(3000.0),
        "feii_shift": np.array(0.0),
        "log_ebv_agn": np.array(np.log(1.0e-12)),
    }
    tr = trace(substitute(seed(grahsp_photometric_model, jax.random.PRNGKey(1)), data=params)).get_trace(
        context,
        include_components=False,
    )

    assert "spectral_total_model" in tr
    assert "spectral_line_model" in tr
    assert np.asarray(tr["pred_spectrum_fluxes"]["value"]).shape == (3,)


def test_jaxsedfit_spectral_engine_uses_nested_tied_line_config(monkeypatch):
    class _SSPData:
        ssp_lgmet = np.array([-1.0, 0.0])
        ssp_lg_age_gyr = np.array([-1.0, 0.0])
        ssp_wave = np.array([900.0, 2000.0, 5000.0, 10000.0])
        ssp_flux = np.ones((2, 2, 4))

    monkeypatch.setattr("jaxsedfit.context.ssp._load_ssp_templates", lambda fn: _SSPData())

    cfg = FitConfig(
        observation=Observation(object_id="obj", redshift=1.0e-4),
        photometry=PhotometryData(
            filter_names=["f1"],
            fluxes=[1.0],
            errors=[0.1],
        ),
        filters=FilterSet(curves=[FilterCurve(name="f1", wave=[1000.0, 2000.0, 3000.0], transmission=[0.0, 1.0, 0.0])]),
        galaxy=GalaxyConfig(dsps_ssp_fn="fake.h5", n_wave=64, fit_host=False),
        agn=AGNConfig(
            fit_lines=True,
            tied_lines=True,
            fit_feii=True,
            fit_balmer_continuum=True,
            line_flux_scale_mjy=0.1,
        ),
        likelihood=LikelihoodConfig(
            variability_uncertainty=False,
            fit_spectrum_scale=False,
        ),
        spectroscopy=SpectroscopyData(
            wave_obs=[4800.0, 4900.0, 5000.0],
            fluxes=[0.1, 0.12, 0.11],
            errors=[0.02, 0.02, 0.02],
            instrument="sdss",
        ),
        inference=InferenceConfig(map_steps=2),
    )
    context = build_model_context(cfg)

    params = {
        "log_agn_amp": np.array(30.0),
        "uv_slope": np.array(0.0),
        "pl_slope": np.array(-1.0),
        "pl_bend_loc": np.array(GRAHSP_PL_BEND_LOC_A),
        "pl_bend_width": np.array(GRAHSP_PL_BEND_WIDTH),
        "pl_cutoff": np.array(GRAHSP_PL_CUTOFF_A),
        "fcov": np.array(0.1),
        "si": np.array(0.0),
        "cool_lam": np.array(17.0),
        "cool_width": np.array(0.45),
        "hot_lam": np.array(2.0),
        "hot_width": np.array(0.5),
        "log_hot_fcov": np.array(np.log(0.1)),
        "broad_lines_strength": np.array(1.0),
        "narrow_lines_strength": np.array(1.0),
        "log_broad_line_width_kms": np.array(np.log(3000.0)),
        "log_narrow_line_width_kms": np.array(np.log(500.0)),
        "feii_norm": np.array(1.0),
        "feii_fwhm": np.array(3000.0),
        "feii_shift": np.array(0.0),
        "log_ebv_agn": np.array(np.log(1.0e-12)),
    }
    tr = trace(substitute(seed(grahsp_photometric_model, jax.random.PRNGKey(2)), data=params)).get_trace(
        context,
        include_components=True,
    )

    assert "spectral_line_dmu_group" in tr
    assert "spectral_line_sig_group" in tr
    assert "spectral_line_amp_group" in tr
    assert "spectral_line_model_broad" in tr
    assert "spectral_broad_to_sed_broad_line_prior" not in tr
    assert "spectral_narrow_to_sed_narrow_line_prior" not in tr
    assert np.asarray(tr["spectral_line_photometry"]["value"]).shape == (1,)
    assert np.asarray(tr["spectral_extrapolated_broad_photometry"]["value"]).shape == (1,)
    assert np.asarray(tr["spectral_extrapolated_narrow_photometry"]["value"]).shape == (1,)
    assert np.asarray(tr["pred_spectrum_fluxes"]["value"]).shape == (3,)
    assert np.all(np.asarray(tr["constant_agn_fluxes"]["value"]) >= 0.0)
    np.testing.assert_allclose(
        np.asarray(tr["variable_agn_fluxes"]["value"])
        + np.asarray(tr["constant_agn_fluxes"]["value"]),
        np.asarray(tr["agn_fluxes"]["value"]),
    )
    for site in (
        "agn_lines_local_obs_wave",
        "agn_lines_local_obs_sed",
        "total_agn_lines_local_obs_wave",
        "total_agn_lines_local_obs_sed",
    ):
        assert site in tr
    expected_agn_obs = (
        np.asarray(tr["disk_obs_sed"]["value"])
        + np.asarray(tr["torus_obs_sed"]["value"])
        + np.asarray(tr["spectral_feii_obs_sed"]["value"])
        + np.asarray(tr["spectral_balmer_obs_sed"]["value"])
        + np.asarray(tr["spectral_line_obs_sed"]["value"])
    )
    np.testing.assert_allclose(
        np.asarray(tr["agn_obs_sed"]["value"]),
        expected_agn_obs,
        rtol=2.0e-10,
        atol=1.0e-40,
    )
    assert np.any(np.asarray(tr["agn_lines_local_obs_sed"]["value"]) > 0.0)
    assert context.spectral_prior_config["standardize_active_priors"] is True
    standardized_amplitudes = [
        name
        for name, site in tr.items()
        if name.startswith("spectral_line_amp_")
        and name.endswith("_std")
        and site.get("type") == "sample"
    ]
    assert standardized_amplitudes
    latent_values = {
        name: np.asarray(site["value"])
        for name, site in tr.items()
        if site.get("type") == "sample" and not site.get("is_observed", False)
    }
    blocks = _joint_dense_mass_blocks(latent_values, context=context)
    line_blocks = [block for block in blocks if any(name.startswith("spectral_line_") for name in block)]
    hb_block_sites = {
        "spectral_line_amp_Hb_std",
        "spectral_line_broad_center_0_std",
        "spectral_line_broad_relative_offsets_0_std",
        "spectral_line_ordered_width_logits_Hb_std",
    }
    assert any(hb_block_sites <= set(block) for block in line_blocks)
    flattened_line_sites = [
        name for block in line_blocks for name in block
    ]
    assert {
        name for name in latent_values if name.startswith("spectral_line_")
    } == set(flattened_line_sites)
    assert len(flattened_line_sites) == len(set(flattened_line_sites))
    assert all(set(block) <= set(latent_values) for block in line_blocks)


def test_spectral_tied_line_model_runs_svi_jit(monkeypatch):
    class _SSPData:
        ssp_lgmet = np.array([-1.0, 0.0])
        ssp_lg_age_gyr = np.array([-1.0, 0.0])
        ssp_wave = np.array([900.0, 2000.0, 5000.0, 10000.0])
        ssp_flux = np.ones((2, 2, 4))

    monkeypatch.setattr("jaxsedfit.context.ssp._load_ssp_templates", lambda fn: _SSPData())

    line_table = [
        {
            "lambda": 5008.24,
            "linename": "OIII5007",
            "compname": "Hb",
            "ngauss": 1,
            "inisca": 0.01,
            "minsca": 1.0e-6,
            "maxsca": 1.0,
            "inisig": 1.0e-3,
            "minsig": 1.0e-4,
            "maxsig": 1.0e-2,
            "voff": 0.01,
            "vindex": 1,
            "windex": 1,
            "findex": 1,
            "fvalue": 1.0,
        }
    ]
    cfg = FitConfig(
        observation=Observation(object_id="obj", redshift=1.0e-4),
        photometry=PhotometryData(filter_names=["f1"], fluxes=[1.0], errors=[0.1]),
        filters=FilterSet(curves=[FilterCurve(name="f1", wave=[1000.0, 2000.0, 3000.0], transmission=[0.0, 1.0, 0.0])]),
        galaxy=GalaxyConfig(dsps_ssp_fn="fake.h5", n_wave=64, fit_host=False),
        agn=AGNConfig(
            fit_lines=True,
            tied_lines=True,
            fit_feii=True,
            line_table=line_table,
            line_flux_scale_mjy=0.1,
        ),
        likelihood=LikelihoodConfig(
            variability_uncertainty=False,
            fit_spectrum_scale=False,
        ),
        spectroscopy=SpectroscopyData(
            wave_obs=[4900.0, 5000.0, 5100.0],
            fluxes=[0.1, 0.12, 0.11],
            errors=[0.02, 0.02, 0.02],
            instrument="sdss",
        ),
        inference=InferenceConfig(map_steps=1, learning_rate=1.0e-3),
    )

    fitter = JAXSEDFit(cfg)
    result = fitter.fit_map(steps=1, progress_bar=False)

    assert result.samples is fitter.samples
    assert result.method == "map"
    assert "log_agn_amp" in result.median
    assert np.asarray(fitter.map_result["losses"]).shape == (1,)
    assert np.isfinite(float(np.asarray(fitter.map_result["losses"])[0]))
    diagnostics = result.predict(kind="photometry").median
    assert float(diagnostics["sed_n_eff"]) == 1.0
    assert float(diagnostics["spectroscopy_n_eff"]) == 3.0
    assert float(diagnostics["joint_n_eff"]) == 4.0
    assert np.isfinite(float(diagnostics["sed_reduced_chi2"]))
    assert np.isfinite(float(diagnostics["spectroscopy_reduced_chi2"]))
    assert np.isfinite(float(diagnostics["joint_reduced_chi2"]))


def test_plot_spectrum_adapts_joint_predictive(monkeypatch):
    from jaxsedfit.plotting import spectral as spectral_plotting
    captured = {}

    def _fake_plot_fig(self, **kwargs):
        captured["wave"] = np.asarray(self.wave)
        captured["flux"] = np.asarray(self.flux)
        captured["model_total"] = np.asarray(self.model_total)
        captured["err"] = np.asarray(self.err)
        captured["err_effective"] = np.asarray(self.err_effective)
        captured["host"] = np.asarray(self.host)
        captured["line"] = np.asarray(self.f_line_model)
        captured["bc"] = np.asarray(self.f_bc_model)
        captured["custom_components"] = dict(self.custom_components)
        captured["custom_line_components"] = dict(self.custom_line_components)
        captured["pred_bands"] = self.pred_bands
        captured["use_psf_phot"] = self.use_psf_phot
        captured["psf_bands"] = list(self.psf_bands)
        captured["psf_mags"] = np.asarray(self.psf_mags)
        captured["psf_mag_errs"] = np.asarray(self.psf_mag_errs)
        captured["kwargs"] = kwargs
        self.fig = "fig"

    monkeypatch.setattr(spectral_plotting, "plot_fig", _fake_plot_fig)

    fitter = JAXSEDFit.__new__(JAXSEDFit)
    fitter.config = SimpleNamespace(
        observation=SimpleNamespace(object_id="obj", redshift=1.0),
        photometry=SimpleNamespace(
            filter_names=["W1", "r_sdss", "u_sdss", "g_sdss", "z_sdss", "i_sdss"],
            photometry_method=["catalog", "psf", "psf", "catalog", "psf", "psf"],
        ),
        agn=SimpleNamespace(
            custom_components=(
                SimpleNamespace(
                    output_name="bal_civ",
                    deterministic_site_name="custom_bal_civ_model",
                ),
            ),
        ),
    )
    fitter.context = SimpleNamespace(
        fluxes=np.asarray([1.0, 2.0, 4.0, 3.0, 5.0, -1.0]),
        errors=np.asarray([0.1, 0.2, 0.8, 0.3, 0.5, 0.1]),
        data_mask=np.asarray([True, True, True, True, False, True]),
        spec_wave_obs=np.asarray([4000.0, 5000.0, 6000.0]),
        spec_fluxes=np.asarray([1.0, 2.0, 3.0]),
        spec_errors=np.asarray([0.1, 0.2, 0.3]),
        spec_mask=np.asarray([True, True, True]),
        spec_spectrum_index=np.asarray([0, 0, 0]),
    )
    def _fake_predict(posterior="latest", *, extra_return_sites=()):
        captured["extra_return_sites"] = tuple(extra_return_sites)
        return {
            "obs_wave": np.asarray([[4000.0, 5000.0, 6000.0], [4000.0, 5000.0, 6000.0]]),
            "pred_spectrum_fluxes": np.asarray([[1.1, 2.2, 3.3], [1.3, 2.4, 3.5]]),
            "spec_host_model_fluxes": np.asarray([[0.2, 0.3, 0.4], [0.25, 0.35, 0.45]]),
            "spec_disk_model_fluxes": np.asarray([[0.5, 0.6, 0.7], [0.55, 0.65, 0.75]]),
            "spectrum_sigma_tot": np.asarray([[0.2, 0.3, 0.4], [0.4, 0.5, 0.6]]),
            "spec_torus_model_fluxes": np.asarray([[0.05, 0.06, 0.07], [0.055, 0.065, 0.075]]),
            "spectral_continuum_model": np.asarray([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]),
            "spectral_line_model": np.asarray([[0.1, 0.2, 0.3], [0.3, 0.4, 0.5]]),
            "spectral_line_model_aperture": np.asarray([[1.0, 1.0, 1.0], [3.0, 3.0, 3.0]]),
            "spectral_line_model_broad": np.asarray([[0.6, 0.7, 0.8], [0.8, 0.9, 1.0]]),
            "spectral_line_model_narrow": np.asarray([[0.4, 0.3, 0.2], [0.6, 0.5, 0.4]]),
            "spectral_line_model_narrow_aperture": np.asarray([[0.2, 0.15, 0.1], [0.3, 0.25, 0.2]]),
            "spectral_custom_bal_civ_model": np.asarray(
                [[-0.1, -0.2, -0.1], [-0.2, -0.3, -0.2]]
            ),
            "spectrum_scale_fit": np.asarray([2.0, 2.0]),
            "spectrum_host_capture_fraction": np.asarray([0.5, 0.5]),
            "host_obs_sed": np.asarray([[1.0e-20, 2.0e-20, 3.0e-20], [1.0e-20, 2.0e-20, 3.0e-20]]),
            "disk_obs_sed": np.asarray([[2.0e-20, 2.0e-20, 2.0e-20], [2.0e-20, 2.0e-20, 2.0e-20]]),
            "torus_obs_sed": np.asarray([[0.5e-20, 0.5e-20, 0.5e-20], [0.5e-20, 0.5e-20, 0.5e-20]]),
            "dust_obs_sed": np.asarray([[0.1e-20, 0.1e-20, 0.1e-20], [0.1e-20, 0.1e-20, 0.1e-20]]),
            "line_obs_sed": np.zeros((2, 3)),
            "feii_obs_sed": np.zeros((2, 3)),
            "nebular_lines_obs_sed": np.asarray([[0.2e-20, 0.3e-20, 0.2e-20], [0.2e-20, 0.3e-20, 0.2e-20]]),
        }

    fitter.predict = _fake_predict

    fig = fitter.plot_spectrum(show_plot=False, plot_residual=False)

    assert fig == "fig"
    assert captured["wave"].tolist() == [2000.0, 2500.0, 3000.0]
    assert np.all(captured["model_total"] > captured["flux"] * 0.0)
    np.testing.assert_allclose(
        captured["err_effective"],
        JAXSEDFit._mjy_to_rest_flambda_1e17(np.asarray([4000.0, 5000.0, 6000.0]), np.asarray([0.3, 0.4, 0.5]), 1.0),
    )
    assert np.all(captured["host"] > 0.0)
    np.testing.assert_allclose(
        captured["line"],
        JAXSEDFit._mjy_to_rest_flambda_1e17(
            np.asarray([4000.0, 5000.0, 6000.0]),
            2.0 * np.asarray([2.0, 2.0, 2.0]),
            1.0,
        ),
    )
    assert "jaxsedfit_torus" in captured["custom_components"]
    assert "jaxsedfit_host_dust" in captured["custom_components"]
    assert "bal_civ" in captured["custom_components"]
    assert np.nanmax(captured["custom_components"]["bal_civ"]) < 0.0
    assert "spectral_custom_bal_civ_model" in captured["extra_return_sites"]
    assert "jaxsedfit_sed_lines" not in captured["custom_components"]
    assert "jaxsedfit_nebular_lines" not in captured["custom_components"]
    assert set(captured["custom_line_components"]) == {"broad_lines", "narrow_lines"}
    np.testing.assert_allclose(
        captured["custom_line_components"]["broad_lines"],
        JAXSEDFit._mjy_to_rest_flambda_1e17(
            np.asarray([4000.0, 5000.0, 6000.0]),
            2.0 * np.asarray([0.7, 0.8, 0.9]),
            1.0,
        ),
    )
    np.testing.assert_allclose(
        captured["custom_line_components"]["narrow_lines"],
        JAXSEDFit._mjy_to_rest_flambda_1e17(
            np.asarray([4000.0, 5000.0, 6000.0]),
            2.0 * np.asarray([0.25, 0.2, 0.15]),
            1.0,
        ),
    )
    assert "total_model" in captured["pred_bands"]
    assert "host" in captured["pred_bands"]
    assert "PL" in captured["pred_bands"]
    assert "jaxsedfit_torus" in captured["pred_bands"]
    assert "bal_civ" in captured["pred_bands"]
    bal_lo, bal_hi = captured["pred_bands"]["bal_civ"]
    assert np.nanmax(bal_lo) < 0.0
    assert np.nanmax(bal_hi) < 0.0
    assert "broad_lines" in captured["pred_bands"]
    assert "narrow_lines" in captured["pred_bands"]
    assert captured["use_psf_phot"] is True
    assert captured["psf_bands"] == ["u", "r"]
    np.testing.assert_allclose(
        captured["psf_mags"],
        -2.5 * np.log10(np.asarray([4.0, 2.0]) * 1.0e-26) - 48.60,
    )
    np.testing.assert_allclose(
        captured["psf_mag_errs"],
        (2.5 / np.log(10.0)) * np.asarray([0.8 / 4.0, 0.2 / 2.0]),
    )
    lo, hi = captured["pred_bands"]["total_model"]
    assert lo.shape == captured["wave"].shape
    assert hi.shape == captured["wave"].shape
    assert np.all(hi >= lo)
    assert captured["kwargs"]["show_plot"] is False
    assert captured["kwargs"]["plot_residual"] is False

    fig = fitter.plot_spectrum(show_plot=False, plot_residual=False, show_nebular_lines=True)
    assert fig == "fig"
    assert "jaxsedfit_nebular_lines" in captured["custom_components"]
    assert "jaxsedfit_sed_lines" not in captured["custom_components"]
    assert np.nanmax(captured["custom_components"]["jaxsedfit_nebular_lines"]) > 0.0
    assert "jaxsedfit_nebular_lines" in captured["pred_bands"]

    # One capture fraction per spectrum, as the predictive returns it: shape (draws, 1).
    host_before = captured["host"]
    fitter.predict = lambda posterior="latest", *, extra_return_sites=(): {
        **_fake_predict(posterior, extra_return_sites=extra_return_sites),
        "spectrum_host_capture_fraction": np.asarray([[0.5], [0.5]]),
    }
    assert fitter.plot_spectrum(show_plot=False, plot_residual=False) == "fig"
    np.testing.assert_allclose(captured["host"], host_before)

    # The high-order Balmer series is drawn with the broad and total lines, not the Balmer continuum.
    line_before = captured["line"]
    broad_before = captured["custom_line_components"]["broad_lines"]
    series_mjy = np.asarray([0.0, 0.1, 0.3])
    fitter.predict = lambda posterior="latest", *, extra_return_sites=(): {
        **_fake_predict(posterior, extra_return_sites=extra_return_sites),
        "spectral_balmer_model": np.asarray([[1.0, 0.6, 0.4], [1.0, 0.6, 0.4]]),
        "spectral_balmer_series_model": np.asarray([series_mjy, series_mjy]),
    }
    assert fitter.plot_spectrum(show_plot=False, plot_residual=False) == "fig"
    rest_wave_obs = np.asarray([4000.0, 5000.0, 6000.0])
    series_plot = JAXSEDFit._mjy_to_rest_flambda_1e17(rest_wave_obs, 2.0 * series_mjy, 1.0)
    np.testing.assert_allclose(
        captured["bc"],
        JAXSEDFit._mjy_to_rest_flambda_1e17(rest_wave_obs, 2.0 * (np.asarray([1.0, 0.6, 0.4]) - series_mjy), 1.0),
    )
    np.testing.assert_allclose(captured["line"], line_before + series_plot)
    np.testing.assert_allclose(captured["custom_line_components"]["broad_lines"], broad_before + series_plot)
    bc_lo, bc_hi = captured["pred_bands"]["Balmer_cont"]
    np.testing.assert_allclose(bc_lo, captured["bc"])
    np.testing.assert_allclose(bc_hi, captured["bc"])


def test_spectral_plot_psf_photometry_rejects_duplicate_band():
    fitter = JAXSEDFit.__new__(JAXSEDFit)
    fitter.config = SimpleNamespace(
        photometry=SimpleNamespace(
            filter_names=["u_sdss", "u_sdss"],
            photometry_method=["psf", "psf"],
        )
    )
    fitter.context = SimpleNamespace(
        fluxes=np.asarray([1.0, 2.0]),
        errors=np.asarray([0.1, 0.2]),
        data_mask=np.asarray([True, True]),
    )

    with pytest.raises(ValueError, match="at most one PSF measurement.*u_sdss"):
        fitter._sdss_psf_photometry_for_spectral_plot()


def test_spectral_plot_photometry_helpers_return_observed_and_synthetic_points():
    from jaxsedfit.plotting.spectral import observed_photometry_for_plot, synthetic_photometry_for_plot

    plotter = SimpleNamespace(
        use_psf_phot=True,
        psf_bands=list("ugriz"),
        psf_mags=np.asarray([20.0, 19.5, 19.0, 18.5, 18.0]),
        psf_mag_errs=np.full(5, 0.1),
        z=0.5,
        wave=np.linspace(1800.0, 8000.0, 5000),
        model_total=np.full(5000, 10.0),
    )

    observed = observed_photometry_for_plot(plotter)
    synthetic = synthetic_photometry_for_plot(plotter)

    assert observed is not None
    assert synthetic is not None
    for points in (observed, synthetic):
        assert all(np.asarray(values).shape == (5,) for values in points)
        assert all(np.all(np.isfinite(values)) for values in points)
    assert np.all(observed[2] > 0.0)
    assert np.all(synthetic[2] > 0.0)


def test_spectral_plot_uses_standardized_residuals_and_public_label():
    from jaxsedfit.plotting.sed import _STANDARDIZED_RESIDUAL_LABEL, _standardized_residuals

    residual = _standardized_residuals(
        data=[2.0, 5.0, np.nan, 4.0],
        model=[1.0, 4.0, 2.0, 5.0],
        uncertainty=[0.5, 0.25, 1.0, 0.0],
    )

    np.testing.assert_allclose(residual[:2], [2.0, 4.0])
    assert np.isnan(residual[2:]).all()
    assert _STANDARDIZED_RESIDUAL_LABEL == "Std. Resid."


def test_config_rejects_invalid_redshift_pdf():
    cfg = FitConfig(
        observation=Observation(object_id="obj", redshift=0.1, redshift_mode="fit"),
        photometry=PhotometryData(filter_names=["f1"], fluxes=[1.0], errors=[0.1]),
        filters=FilterSet(curves=[FilterCurve(name="f1", wave=[1000.0, 2000.0, 3000.0], transmission=[0.0, 1.0, 0.0])]),
        galaxy=GalaxyConfig(dsps_ssp_fn="fake.h5", n_wave=64),
        agn=AGNConfig(),
        likelihood=LikelihoodConfig(),
        inference=InferenceConfig(map_steps=2),
        prior_config=PriorConfig(
            redshift=RedshiftPriorConfig(
                z_grid=[0.3, 0.2, 0.4],
                pdf=[0.2, 0.5, 0.3],
            )
        ),
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        cfg.validate()


def test_config_rejects_zero_redshift_without_explicit_distance():
    cfg = FitConfig(
        observation=Observation(object_id="local", redshift=0.0),
        photometry=PhotometryData(filter_names=["f1"], fluxes=[1.0], errors=[0.1]),
    )
    with pytest.raises(ValueError, match="strictly positive"):
        cfg.validate()


def test_config_rejects_redshift_pdf_touching_zero():
    cfg = FitConfig(
        observation=Observation(object_id="obj", redshift=0.1, redshift_mode="fit"),
        photometry=PhotometryData(filter_names=["f1"], fluxes=[1.0], errors=[0.1]),
        prior_config=PriorConfig(
            redshift=RedshiftPriorConfig(
                z_grid=[0.0, 0.1, 0.2],
                pdf=[0.2, 0.5, 0.3],
            )
        ),
    )
    with pytest.raises(ValueError, match="strictly positive"):
        cfg.validate()


def test_igm_transmission_on_rest_grid_is_near_unity_redward_of_lyman_alpha():
    rest_wave = np.array([1500.0, 1216.0, 1000.0, 912.0, 800.0], dtype=float)
    cache = _build_igm_cache_jax(rest_wave)
    transmission = np.asarray(_build_fixed_igm_jax(cache, 1.0), dtype=float)

    assert transmission[0] > 0.99
    assert transmission[1] > 0.95
    assert transmission[2] < 1.0
    assert transmission[3] < transmission[2]
    assert transmission[4] < transmission[3]


def test_dynamic_and_fixed_igm_evaluators_match():
    rest_wave = np.array([1500.0, 1216.0, 1000.0, 912.0, 800.0], dtype=float)
    cache = _build_igm_cache_jax(rest_wave)

    fixed = np.asarray(_build_fixed_igm_jax(cache, 2.0), dtype=float)
    dynamic = np.asarray(_igm_transmission(cache, 2.0), dtype=float)

    assert np.allclose(dynamic, fixed)


def test_cigale_igm_has_finite_redshift_gradient_away_from_breaks():
    rest_wave = np.array([400.0, 700.0, 850.0, 1000.0, 1100.0], dtype=float)
    cache = _build_igm_cache_jax(rest_wave)

    gradient = jax.grad(lambda z: jnp.sum(_igm_transmission(cache, z)))(2.3)

    assert np.isfinite(float(gradient))
    assert float(gradient) != 0.0


@pytest.mark.parametrize(
    ("redshift", "expected"),
    [
        (0.0, [1.0] * 14),
        (
            1.0,
            [
                0.9894695081807627, 0.8047814563025332, 0.469797051674372,
                0.5006698438923702, 0.6263263010411965, 0.9170078562913831,
                0.9712357914069667, 0.9779976377529525, 0.9794058532748684,
                0.978099815015404, 0.9812548237094142, 0.9730320130680872,
                1.0, 1.0,
            ],
        ),
        (
            3.0,
            [
                0.8393095579193087, 0.07801575335662445, 0.023072199153607205,
                0.03328977636059566, 0.09183669868503967, 0.497414730477263,
                0.6402215246125254, 0.7209904907133703, 0.7439335942798158,
                0.7309904047874979, 0.781980671598943, 0.7009704533516865,
                1.0, 1.0,
            ],
        ),
        (
            5.0,
            [
                0.4360492092375524, 0.0007002535973785085, 3.2500325606542065e-05,
                7.992945118685922e-05, 0.000935517126255898, 0.052563092065358925,
                0.0955437058706739, 0.19508756202041233, 0.23544159675752477,
                0.21462597115802082, 0.30954036864292406, 0.15970475051041755,
                1.0, 1.0,
            ],
        ),
        (
            8.0,
            [
                0.02234772395609677, 1.891743779078237e-11, 3.654617375483278e-15,
                2.042103572067685e-14, 5.037730646286129e-12, 4.23528236670826e-08,
                1.6112720239855764e-07, 2.5450367506636165e-05, 9.484117175650355e-05,
                5.3359327785828654e-05, 0.000695519421210653, 1.149091850708478e-05,
                1.0, 1.0,
            ],
        ),
    ],
)
def test_igm_matches_cigale_v2025_1_static_reference(redshift, expected):
    """Regression values generated by official CIGALE v2025.1 redshifting.py."""
    rest_wave = np.array(
        [100.0, 300.0, 500.0, 700.0, 800.0, 900.0, 912.0, 950.0,
         1000.0, 1025.0, 1100.0, 1215.0, 1217.0, 1500.0],
        dtype=float,
    )
    cache = _build_igm_cache_jax(rest_wave)
    transmission = np.asarray(_build_fixed_igm_jax(cache, redshift), dtype=float)

    np.testing.assert_allclose(transmission, expected, rtol=2.0e-12, atol=1.0e-15)


def test_zero_scatter_metallicity_weights_interpolate_in_log_z():
    from dsps.sed.metallicity_weights import calc_lgmet_weights_from_lognormal_mdf

    grid = jnp.linspace(-4.35, -1.35, 13)
    on_grid = np.asarray(_lgmet_weights(grid[4], 0.0, grid))
    np.testing.assert_allclose(on_grid, np.eye(13)[4], atol=1.0e-12)

    lgmet = np.log10(0.019)
    weights = np.asarray(_lgmet_weights(lgmet, 0.0, grid))
    assert np.count_nonzero(weights) == 2
    assert weights.sum() == pytest.approx(1.0)
    assert np.sum(weights * np.asarray(grid)) == pytest.approx(lgmet)

    grad = jax.grad(lambda x: jnp.sum(_lgmet_weights(x, 0.0, grid) * grid))(jnp.asarray(lgmet))
    assert grad == pytest.approx(1.0)
    np.testing.assert_allclose(np.asarray(_lgmet_weights(1.0, 0.0, grid)), np.eye(13)[-1], atol=1.0e-12)

    np.testing.assert_allclose(
        np.asarray(_lgmet_weights(lgmet, 0.2, grid)),
        np.asarray(calc_lgmet_weights_from_lognormal_mdf(lgmet, 0.2, grid)),
    )


def test_seeing_aperture_capture_matches_brute_force_and_limits():
    from jaxsedfit.context.spectral_data import (
        SPEC_CAPTURE_LOG_R_GRID,
        _seeing_aperture_capture,
        spectral_aperture_capture_tables,
    )

    # Brute-force reference: the capture-law profile convolved with the seeing on a 2D
    # grid (3" fiber, 1.5" FWHM), values from a 1024^2 FFT over 64".
    got = _seeing_aperture_capture(np.array([0.3, 1.0, 2.0, 3.0]), 1.5, 1.5)
    np.testing.assert_allclose(got, [0.857, 0.569, 0.305, 0.178], rtol=0.01)

    host, agn = spectral_aperture_capture_tables(
        [3.0, 3.0, 3.0, np.nan], [1.5, 1.5, np.nan, np.nan], ["point_source", "aperture", "point_source", "point_source"]
    )
    point = 1.0 - np.exp(-(1.5**2) / (2.0 * (1.5 / 2.354820045) ** 2))
    np.testing.assert_allclose(agn, [1.0, point, 1.0, 1.0])
    # A point-like host is fully captured once the spectrum is calibrated for point sources.
    np.testing.assert_allclose(host[0, 0], 1.0, atol=1e-4)
    np.testing.assert_allclose(host[1, 0], point, atol=1e-4)
    # Only an aperture: the capture law at the aperture radius.
    r = np.exp(SPEC_CAPTURE_LOG_R_GRID)
    np.testing.assert_allclose(host[2], 2.25 / (2.25 + r**2))
    np.testing.assert_allclose(host[3], 1.0)


def test_unlabeled_photometry_without_scale_is_total_flux(monkeypatch):
    class _SSPData:
        ssp_lgmet = np.array([-1.0, 0.0])
        ssp_lg_age_gyr = np.array([-1.0, 0.0])
        ssp_wave = np.array([900.0, 2000.0, 5000.0, 10000.0])
        ssp_flux = np.ones((2, 2, 4))

    monkeypatch.setattr("jaxsedfit.context.ssp._load_ssp_templates", lambda fn: _SSPData())
    methods = [None, "catalog", "unknown", "psf", "aperture", "fiber", "model"]
    cfg = FitConfig(
        observation=Observation(object_id="obj", redshift=0.1),
        photometry=PhotometryData(
            filter_names=[f"f{i}" for i in range(len(methods))],
            fluxes=np.ones(len(methods)),
            errors=np.full(len(methods), 0.1),
            photometry_method=methods,
        ),
        filters=FilterSet(
            curves=[
                FilterCurve(name=f"f{i}", wave=[1000.0, 2000.0, 3000.0], transmission=[0.0, 1.0, 0.0])
                for i in range(len(methods))
            ]
        ),
        galaxy=GalaxyConfig(dsps_ssp_fn="fake.h5", n_wave=64),
        agn=AGNConfig(),
        inference=InferenceConfig(map_steps=2),
    )

    context = build_model_context(cfg)

    assert context.photometry_total_capture.tolist() == [True, True, True, False, False, False, True]


def test_ssp_contraction_preserves_small_weight_changes_even_with_legacy_basis():
    from jaxsedfit.model.stellar import _contract_ssp_basis

    rng = np.random.default_rng(0)
    weights = jnp.full((3, 5), 0.125, dtype=jnp.float64)
    shifted = weights.at[0, 0].add(1e-10)
    np.testing.assert_array_equal(shifted.astype(jnp.float32), weights.astype(jnp.float32))
    for dtype in (jnp.float32, jnp.float64):
        basis = jnp.asarray(rng.uniform(0.1, 1.0, (3, 5, 7)), dtype=dtype)
        axes = ((0, 1), (0, 1))
        result = _contract_ssp_basis(shifted, basis, axes, scale=3.0)
        assert result.dtype == jnp.float64
        expected = 3.0 * np.tensordot(shifted, np.asarray(basis, dtype=float), axes=axes)
        np.testing.assert_allclose(result, expected, rtol=1e-14)
        assert jnp.all(result > _contract_ssp_basis(weights, basis, axes, scale=3.0))


def test_young_host_contraction_slices_the_young_ages():
    from jaxsedfit.model.stellar import _young_age_indices, _young_host_rest_on_basis

    rng = np.random.default_rng(1)
    lg_age = np.log10(np.array([1.0e-3, 5.0e-3, 9.0e-3, 0.1, 1.0, 10.0]))  # Gyr
    basis = SimpleNamespace(ssp_lg_age_gyr=jnp.asarray(lg_age), rest_llambda=jnp.asarray(rng.random((2, 6, 4)), dtype=jnp.float32))
    host_state = {"formed_mass": jnp.asarray(3.0), "host_ssp_weights": jnp.asarray(rng.random((2, 6)))}
    context = SimpleNamespace(fit_config=SimpleNamespace(nebular=SimpleNamespace(young_age_cut_myr=10.0)))

    np.testing.assert_array_equal(_young_age_indices(basis, 10.0), [0, 1, 2])
    young = (10.0 ** lg_age * 1.0e3 <= 10.0).astype(float)
    expected = 3.0 * np.tensordot(np.asarray(host_state["host_ssp_weights"]) * young[None, :],
                                  np.asarray(basis.rest_llambda, dtype=float), axes=((0, 1), (0, 1)))
    np.testing.assert_allclose(_young_host_rest_on_basis(context, host_state, basis), expected, rtol=1e-13)
    # Traced ages fall back to the mask.
    traced = jax.jit(lambda a: _young_host_rest_on_basis(
        context, host_state, SimpleNamespace(ssp_lg_age_gyr=a, rest_llambda=basis.rest_llambda)))(jnp.asarray(lg_age))
    np.testing.assert_allclose(traced, expected, rtol=1e-13)
