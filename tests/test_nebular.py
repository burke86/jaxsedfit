import numpy as np
import jax
import jax.numpy as jnp
import numpyro.distributions as dist
import pytest
from numpyro.handlers import seed, substitute, trace
from pathlib import Path

from jaxsedfit.config import (
    AGNConfig,
    EmissionLineTemplate,
    FeIITemplate,
    FilterCurve,
    FilterSet,
    FitConfig,
    GalaxyConfig,
    InferenceConfig,
    NebularConfig,
    Observation,
    PhotometryData,
)
from jaxsedfit.model.nebular import _cigale_nebular_correction, _trilinear_nebular_grid
from jaxsedfit.model.line_profiles import _flux_conserving_line_gaussians
from jaxsedfit.model.sed import grahsp_photometric_model
from jaxsedfit.context.nebular import _load_nebular_templates_jax
from jaxsedfit.context.build import build_model_context


REFERENCE = Path(__file__).parent / "fixtures" / "cigale_v2025_1_nebular_reference.npz"


def _mock_config():
    return FitConfig(
        observation=Observation(object_id="obj", redshift=0.01),
        photometry=PhotometryData(filter_names=["f1"], fluxes=[1.0], errors=[0.1]),
        filters=FilterSet(curves=[FilterCurve(name="f1", wave=[1000.0, 2000.0, 3000.0], transmission=[0.0, 1.0, 0.0])]),
        galaxy=GalaxyConfig(dsps_ssp_fn="fake.h5", rest_wave_min=100.0, rest_wave_max=10000.0, n_wave=96, sfh_n_steps=16),
        agn=AGNConfig(
            fit_agn=False,
            feii_template=FeIITemplate(name="fe", wave=[1000.0, 2000.0], lumin=[1.0, 0.5], wavelength_unit="angstrom"),
            emission_line_template=EmissionLineTemplate(
                wave=[121.6, 486.1],
                lumin_blagn=[1.0, 0.5],
                lumin_sy2=[0.2, 0.1],
                lumin_liner=[0.1, 0.05],
                wavelength_unit="angstrom",
            ),
        ),
        inference=InferenceConfig(map_steps=2),
    )


def _patch_ssp(monkeypatch):
    class _SSPData:
        ssp_lgmet = np.array([-2.0, -1.0, -0.3, 0.0])
        ssp_lg_age_gyr = np.array([-3.0, -2.0, -1.0, 0.0])
        ssp_wave = np.array([100.0, 500.0, 900.0, 2000.0, 5000.0, 10000.0])
        ssp_flux = np.ones((4, 4, 6))

    monkeypatch.setattr("jaxsedfit.context.ssp._load_ssp_templates", lambda fn: _SSPData())
    monkeypatch.setattr("jaxsedfit.context.ssp._SSP_DATA_CACHE", {})
    monkeypatch.setattr("jaxsedfit.context.ssp._HOST_BASIS_CACHE", {})


def test_nebular_config_validates_escape_and_dust_fraction():
    assert np.isclose(NebularConfig().zgas, 0.019)
    NebularConfig(enabled=True, f_esc=0.2, f_dust=0.3).validate()
    for kwargs in ({"f_esc": -0.1}, {"f_dust": 1.2}, {"f_esc": 0.7, "f_dust": 0.4}):
        cfg = NebularConfig(enabled=True, **kwargs)
        try:
            cfg.validate()
        except ValueError:
            pass
        else:
            raise AssertionError(f"NebularConfig accepted invalid values: {kwargs}")


def test_default_galaxy_metallicity_policy_matches_nebular_default():
    cfg = GalaxyConfig()
    assert cfg.tie_stellar_nebular_metallicity is True
    assert cfg.stellar_metallicity == pytest.approx(NebularConfig().zgas)
    assert cfg.stellar_metallicity_scatter == pytest.approx(0.0)


def test_nebular_correction_matches_cigale_v2025_1_static_reference():
    f_esc = jnp.asarray([0.0, 0.2, 0.05, 0.8, 1.0])
    f_dust = jnp.asarray([0.0, 0.1, 0.4, 0.15, 0.0])
    expected = np.asarray(
        [1.0, 0.5936883629191322, 0.43354720439963335, 0.03190699975265889, 0.0]
    )

    correction = np.asarray(_cigale_nebular_correction(f_esc, f_dust))

    np.testing.assert_allclose(correction, expected, rtol=2.0e-12, atol=0.0)


def test_nebular_line_profile_matches_cigale_v2025_1_static_reference():
    """Match CIGALE's FWHM Gaussian after converting nm^-1 to Angstrom^-1."""
    wave = np.asarray(
        [
            4984.989615716083,
            4988.742211787062,
            4992.494807858042,
            4996.247403929021,
            5000.0,
            5003.752596070979,
            5007.505192141958,
            5011.257788212938,
            5015.010384283917,
        ]
    )
    expected = np.asarray(
        [
            8.196692533032661e-12,
            4.517114260988172e-7,
            1.100141448899796e-3,
            1.1841344008339208e-1,
            5.632724218363989e-1,
            1.1841344008339208e-1,
            1.100141448899796e-3,
            4.517114260988172e-7,
            8.196692533032661e-12,
        ]
    )

    profile = np.asarray(
        _flux_conserving_line_gaussians(
            wave,
            jnp.asarray([5000.0]),
            jnp.asarray([3.0]),
            300.0,
        )
    )

    np.testing.assert_allclose(profile, expected, rtol=5.0e-12, atol=1.0e-18)


def test_vendored_nebular_resources_are_cigale_v2025_1():
    with np.load("src/jaxsedfit/resources/nebular/nebular_lines.npz") as lines, np.load(
        "src/jaxsedfit/resources/nebular/nebular_continuum.npz"
    ) as cont:
        assert str(lines["cigale_version"]) == "2025.1"
        assert str(cont["cigale_version"]) == "2025.1"
        assert str(lines["cigale_git_tag"]) == "v2025.1"
        assert str(lines["cigale_git_commit"]) == "29cb909fe2636800b4acdb1dfc7129d8c8494a24"
        assert np.array_equal(lines["z_grid"], cont["z_grid"])
        assert np.array_equal(lines["logu_grid"], cont["logu_grid"])
        assert np.array_equal(lines["ne_grid"], cont["ne_grid"])


def test_nebular_resources_match_cigale_v2025_1_static_reference():
    with np.load(REFERENCE) as ref, np.load("src/jaxsedfit/resources/nebular/nebular_lines.npz") as lines, np.load(
        "src/jaxsedfit/resources/nebular/nebular_continuum.npz"
    ) as cont:
        z_idx = int(np.where(np.isclose(lines["z_grid"], 0.02))[0][0])
        u_idx = int(np.where(np.isclose(lines["logu_grid"], -2.0))[0][0])
        ne_idx = int(np.where(np.isclose(lines["ne_grid"], 100.0))[0][0])

        assert str(ref["cigale_version"]) == "2025.1"
        assert np.array_equal(lines["z_grid"], ref["z_grid"])
        assert np.array_equal(lines["logu_grid"], ref["logu_grid"])
        assert np.array_equal(lines["ne_grid"], ref["ne_grid"])
        assert np.array_equal(lines["line_name"][ref["line_indices"]], ref["line_names"])
        assert np.allclose(lines["line_wave_a"][ref["line_indices"]], ref["line_wave_a"], rtol=0.0, atol=1.0e-10)
        assert np.allclose(
            lines["line_lumin_per_photon"][z_idx, u_idx, ne_idx, ref["line_indices"]],
            ref["line_lumin_z002_logu_m2_ne100"],
            rtol=2.0e-7,
            atol=0.0,
        )
        assert np.allclose(cont["continuum_wave_a"][ref["continuum_indices"]], ref["continuum_wave_a"], rtol=0.0, atol=1.0e-10)
        assert np.allclose(
            cont["continuum_lumin_per_a_per_photon"][z_idx, u_idx, ne_idx, ref["continuum_indices"]],
            ref["continuum_lumin_z002_logu_m2_ne100"],
            rtol=2.0e-7,
            atol=0.0,
        )


def test_nebular_template_loader_uses_v2025_1_grid():
    templates = _load_nebular_templates_jax(True)

    assert np.isclose(np.asarray(templates.z_grid), 0.02).any()
    assert np.isclose(np.asarray(templates.logu_grid), -2.0).any()
    assert np.isclose(np.asarray(templates.ne_grid), 100.0).any()
    assert templates.line_lumin_per_photon.shape == (26, 31, 3, 129)
    assert templates.continuum_lumin_per_a_per_photon.shape == (26, 31, 3, 1600)


def test_nebular_trilinear_interpolation_preserves_grid_points():
    z_grid = jnp.asarray([0.004, 0.02, 0.05])
    logu_grid = jnp.asarray([-3.0, -2.0, -1.0])
    ne_grid = jnp.asarray([10.0, 100.0, 1000.0])
    values = jnp.arange(3 * 3 * 3 * 2, dtype=jnp.float64).reshape(3, 3, 3, 2)

    out = _trilinear_nebular_grid(values, z_grid, logu_grid, ne_grid, 0.02, -2.0, 100.0)

    np.testing.assert_allclose(np.asarray(out), np.asarray(values[1, 1, 1]), rtol=0.0, atol=0.0)


def test_nebular_trilinear_interpolation_has_parameter_gradients():
    z_grid = jnp.asarray([0.004, 0.02, 0.05])
    logu_grid = jnp.asarray([-3.0, -2.0, -1.0])
    ne_grid = jnp.asarray([10.0, 100.0, 1000.0])
    logz = jnp.log10(z_grid)[:, None, None]
    logu = logu_grid[None, :, None]
    logne = jnp.log10(ne_grid)[None, None, :]
    values = logz + 2.0 * logu + 3.0 * logne

    def interp_sum(zgas, nebular_logu, ne):
        return jnp.sum(_trilinear_nebular_grid(values, z_grid, logu_grid, ne_grid, zgas, nebular_logu, ne))

    grads = jax.grad(interp_sum, argnums=(0, 1, 2))(0.01, -2.5, 30.0)

    assert all(np.isfinite(float(g)) for g in grads)
    assert all(abs(float(g)) > 0.0 for g in grads)


def test_nebular_priors_are_truncated_to_template_and_cache_support(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _mock_config()
    cfg.prior_config.nebular.logU = dist.Normal(-2.0, 10.0)
    cfg.prior_config.nebular.zgas = dist.Normal(0.02, 1.0)
    cfg.prior_config.nebular.ne = dist.Normal(100.0, 1.0e5)
    cfg.prior_config.nebular.lines_width = dist.Normal(300.0, 1.0e5)
    context = build_model_context(cfg)

    tr = trace(seed(lambda: grahsp_photometric_model(context, include_components=False), 7)).get_trace()
    expected_bounds = {
        "nebular_logU": (context.nebular_templates_jax.logu_grid[0], context.nebular_templates_jax.logu_grid[-1]),
        "nebular_zgas": (context.nebular_templates_jax.z_grid[0], context.nebular_templates_jax.z_grid[-1]),
        "nebular_ne": (context.nebular_templates_jax.ne_grid[0], context.nebular_templates_jax.ne_grid[-1]),
        "nebular_lines_width": (1.0, 1.0e5),
    }
    for name, (low, high) in expected_bounds.items():
        support = tr[name]["fn"].support
        np.testing.assert_allclose(np.asarray(support.lower_bound), np.asarray(low), rtol=0.0, atol=0.0)
        np.testing.assert_allclose(np.asarray(support.upper_bound), np.asarray(high), rtol=0.0, atol=0.0)
        value = float(np.asarray(tr[name]["value"]))
        assert float(low) <= value <= float(high)


def test_host_basis_lyman_rates_are_finite(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _mock_config()
    context = build_model_context(cfg)

    assert np.all(np.isfinite(context.host_basis.n_ly_per_msun))
    assert np.all(context.host_basis.n_ly_per_msun >= 0.0)
    assert np.any(context.host_basis.n_ly_per_msun > 0.0)


def test_nebular_disabled_outputs_are_zero(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _mock_config()
    cfg.nebular.enabled = False
    context = build_model_context(cfg)
    tr = trace(seed(lambda: grahsp_photometric_model(context, include_components=True), 0)).get_trace()

    assert np.allclose(np.asarray(tr["nebular_rest_sed"]["value"]), 0.0)
    assert np.allclose(np.asarray(tr["nebular_fluxes"]["value"]), 0.0)


def test_nebular_enabled_adds_finite_component(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _mock_config()
    cfg.nebular = NebularConfig(enabled=True, f_esc=0.0, f_dust=0.0, zgas=0.02)
    cfg.prior_config.nebular.logU = dist.Normal(-2.0, 0.01)
    context = build_model_context(cfg)
    tr = trace(seed(lambda: grahsp_photometric_model(context, include_components=True), 1)).get_trace()

    nebular_rest = np.asarray(tr["nebular_rest_sed"]["value"])
    assert np.all(np.isfinite(nebular_rest))
    assert np.any(nebular_rest > 0.0)
    assert "nebular_logU" in tr
    assert "nebular_logU_fit" in tr


def test_nebular_dust_fraction_uses_smooth_remaining_budget(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _mock_config()
    cfg.nebular = NebularConfig(enabled=True, f_esc=0.6, f_dust=0.2, zgas=0.02)
    cfg.prior_config.nebular.f_esc = dist.TruncatedNormal(0.6, 0.1, low=0.0, high=1.0)
    cfg.prior_config.nebular.f_dust = dist.TruncatedNormal(0.5, 0.1, low=0.0, high=1.0)
    context = build_model_context(cfg)
    model = substitute(
        lambda: grahsp_photometric_model(context, include_components=True),
        data={"nebular_f_esc": np.array(0.7), "nebular_f_dust_fraction": np.array(0.5)},
    )
    tr = trace(seed(model, 5)).get_trace()

    assert "nebular_f_dust_fraction" in tr
    assert np.isclose(float(tr["nebular_f_dust_fit"]["value"]), 0.15)
    assert np.isclose(float(tr["nebular_f_dust_fraction_fit"]["value"]), 0.5)
    assert float(tr["nebular_f_esc_fit"]["value"]) + float(tr["nebular_f_dust_fit"]["value"]) <= 1.0


def test_fixed_nebular_line_profile_cache_matches_dynamic_path(monkeypatch):
    _patch_ssp(monkeypatch)
    fixed_cfg = _mock_config()
    fixed_cfg.nebular = NebularConfig(enabled=True, f_esc=0.0, f_dust=0.0, zgas=0.02, logU=-2.0, ne=100.0, lines_width=300.0)
    dynamic_cfg = _mock_config()
    dynamic_cfg.nebular = NebularConfig(enabled=True, f_esc=0.0, f_dust=0.0, zgas=0.02, logU=-2.0, ne=100.0, lines_width=300.0)
    dynamic_cfg.prior_config.nebular.lines_width = dist.Normal(300.0, 1.0)

    fixed_context = build_model_context(fixed_cfg)
    dynamic_context = build_model_context(dynamic_cfg)
    assert fixed_context.fixed_nebular_line_profile_jax is not None
    assert dynamic_context.fixed_nebular_line_profile_jax is None

    data = {"nebular_lines_width": np.array(300.0)}
    fixed_tr = trace(seed(lambda: grahsp_photometric_model(fixed_context, include_components=True), 3)).get_trace()
    dynamic_model = substitute(lambda: grahsp_photometric_model(dynamic_context, include_components=True), data=data)
    dynamic_tr = trace(seed(dynamic_model, 3)).get_trace()

    np.testing.assert_allclose(
        np.asarray(fixed_tr["nebular_lines_rest_sed"]["value"]),
        np.asarray(dynamic_tr["nebular_lines_rest_sed"]["value"]),
        rtol=2.0e-10,
        atol=1.0e-30,
    )


def test_tied_sampled_stellar_metallicity_disables_fixed_nebular_cache(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _mock_config()
    cfg.nebular = NebularConfig(enabled=True, zgas=0.019)
    cfg.galaxy.tie_stellar_nebular_metallicity = True
    cfg.prior_config.host.gal_lgmet = dist.Normal(np.log10(0.019), 0.2)

    context = build_model_context(cfg)

    assert context.fixed_nebular_line_profile_jax is None


def test_fixed_nebular_line_profile_skips_dynamic_gaussian(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _mock_config()
    cfg.nebular = NebularConfig(enabled=True, f_esc=0.0, f_dust=0.0, zgas=0.02, logU=-2.0, ne=100.0, lines_width=300.0)
    context = build_model_context(cfg)
    assert context.fixed_nebular_line_profile_jax is not None

    def _raise_if_called(*args, **kwargs):
        raise AssertionError("Fixed nebular line profile should skip dynamic Gaussian construction.")

    monkeypatch.setattr("jaxsedfit.model.line_profiles._flux_conserving_line_gaussians", _raise_if_called)
    monkeypatch.setattr("jaxsedfit.model.nebular._flux_conserving_line_gaussians", _raise_if_called)
    tr = trace(seed(lambda: grahsp_photometric_model(context, include_components=True), 4)).get_trace()

    assert np.any(np.asarray(tr["nebular_lines_rest_sed"]["value"]) > 0.0)


def test_nebular_escape_fraction_one_suppresses_emission(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _mock_config()
    cfg.nebular = NebularConfig(enabled=True, f_esc=1.0, f_dust=0.0, zgas=0.02)
    context = build_model_context(cfg)
    tr = trace(seed(lambda: grahsp_photometric_model(context, include_components=True), 2)).get_trace()

    assert np.allclose(np.asarray(tr["nebular_rest_sed"]["value"]), 0.0)
