"""Exactness of the spectral fast paths: precomputed Balmer-series comb, metallicity pre-sum of
the spectral-pixel SSP basis, nebular lines restricted to the spectral coverage, and the
pinned end points of the smooth-feature filter grid."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from numpyro.handlers import seed, trace
from numpyro.infer.util import log_density

import jaxsedfit.model.sed as sed_module
from jaxsedfit.config import (
    AGNConfig,
    EmissionLineTemplate,
    FeIITemplate,
    FilterCurve,
    FilterSet,
    GalaxyConfig,
    SpectroscopyData,
)
from jaxsedfit.context.build import build_model_context
from jaxsedfit.model.joint_spectrum import (
    _NEBULAR_LINE_REACH_SIGMA,
    _gal_velocity_allowance_kms,
    _nebular_lines_reaching_spectrum,
    _smooth_feature_grid,
    _spectral_instrumental_sigma_ln,
)
from jaxsedfit.model.metallicity import (
    _fixed_metallicity_host_basis,
    _host_metallicity_parameters,
    _lgmet_weights,
    _resolve_tied_metallicity,
)
from jaxsedfit.model.sed import grahsp_photometric_model
from jaxsedfit.model.stellar import _contract_ssp_basis
from jaxsedfit.simulation import simulation_config
from jaxsedfit.spectral import balmer as B

jax.config.update("jax_enable_x64", True)
C_KMS = 299792.458


@pytest.fixture
def fake_ssp(monkeypatch):
    class _SSPData:
        ssp_lgmet = np.array([-2.0, -1.5, -1.0, -0.5])
        ssp_lg_age_gyr = np.array([-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0])
        ssp_wave = np.geomspace(500.0, 30000.0, 300)
        ssp_flux = np.random.default_rng(0).uniform(0.5, 2.0, (4, 7, 300))

    monkeypatch.setattr("jaxsedfit.context.ssp._load_ssp_templates", lambda fn: _SSPData())
    monkeypatch.setattr("jaxsedfit.context.ssp._SSP_DATA_CACHE", {})
    if hasattr(__import__("jaxsedfit.context.ssp", fromlist=["x"]), "_HOST_BASIS_CACHE"):
        monkeypatch.setattr("jaxsedfit.context.ssp._HOST_BASIS_CACHE", {})


def _joint_config(*, tied=True, fit_host=True, edge_transmission=0.0, redshift=0.5):
    """Joint photometry + spectrum config with host, nebular emission and the Balmer continuum on."""
    rng = np.random.default_rng(1)
    fw = np.linspace(3000.0, 9000.0, 241)
    curves = []
    for i, c in enumerate((4000.0, 6000.0, 8000.0)):
        t = np.clip(np.exp(-0.5 * ((fw - c) / 500.0) ** 2) + 0.05 * rng.random(fw.size), 0, None)
        t[0] = t[-1] = edge_transmission
        curves.append(FilterCurve(name=f"f{i + 1}", wave=fw.tolist(), transmission=t.tolist()))
    cfg = simulation_config(
        ["f1", "f2", "f3"], filters=FilterSet(curves=curves),
        galaxy=GalaxyConfig(dsps_ssp_fn="fake.h5", rest_wave_max=20000.0, n_wave=256, sfh_n_steps=64,
                            tie_stellar_nebular_metallicity=tied),
        agn=AGNConfig(
            feii_template=FeIITemplate(name="fe", wave=[1000.0, 2000.0], lumin=[1.0, 0.5], wavelength_unit="angstrom"),
            emission_line_template=EmissionLineTemplate(
                wave=[121.6, 486.1], lumin_blagn=[1.0, 0.5], lumin_sy2=[0.2, 0.1], lumin_liner=[0.1, 0.05],
                wavelength_unit="angstrom"),
        ),
        redshift=redshift,
    )
    cfg.prior_config.agn.log_amp = dist.Uniform(np.log(1e34), np.log(1e35))
    n_pix = 500
    wave = 3800.0 * np.exp(np.arange(n_pix) * 1.0e-4 * np.log(10.0) * 8)
    flux = 0.05 * (wave / 5000.0) ** -1 * (1.0 + 0.05 * rng.normal(size=n_pix))
    cfg.spectroscopy = SpectroscopyData(wave_obs=wave, fluxes=flux, errors=np.full(n_pix, 0.005),
                                        mask=np.ones(n_pix, bool), instrument="sdss",
                                        aperture_diameter_arcsec=3.0, resolving_power=2000.0)
    cfg.agn.fit_lines = True
    cfg.agn.fit_balmer_continuum = True
    cfg.galaxy.fit_host = fit_host
    cfg.galaxy.fit_host_kinematics = fit_host
    return cfg


def _log_density_and_grad(ctx, seed_value=0):
    def model():
        return grahsp_photometric_model(ctx, include_components=False)

    tr = trace(seed(model, seed_value)).get_trace()
    params = {k: s["value"] for k, s in tr.items() if s["type"] == "sample" and not s["is_observed"]}
    value, grad = jax.value_and_grad(lambda p: log_density(model, (), {}, p)[0])(params)
    return float(value), np.concatenate([np.ravel(np.asarray(grad[k])) for k in sorted(grad)])


# --- Balmer-series comb -------------------------------------------------------------------

@pytest.mark.parametrize("flux_density", ["fnu", "flambda"])
@pytest.mark.parametrize("n_min", [3, 7, 12])
def test_precomputed_comb_equals_the_traced_formula(flux_density, n_min):
    # The formula render_balmer_series used to evaluate on every call.
    freq = jnp.asarray(B._GRID_FREQ)
    scale = 1.37
    weights = jnp.asarray(scale) * jnp.asarray(B.balmer_series_line_weights(flux_density, n_min))
    old = jnp.sum(
        weights[:, None] * jnp.exp(-2.0j * jnp.pi * freq[None, :] * jnp.asarray(B._LINE_OFFSET_LN)[:, None]),
        axis=0,
    )
    new = scale * B._balmer_series_comb(flux_density, n_min)
    np.testing.assert_allclose(new, np.asarray(old), rtol=0, atol=1e-13 * np.max(np.abs(old)))


def test_precomputed_comb_render_is_linear_in_the_scale_under_jit_and_grad():
    wave = jnp.asarray(np.exp(np.linspace(np.log(3000.0), np.log(5000.0), 400)))
    amp, dmu, sig = jnp.asarray([1.0, 0.4]), jnp.asarray([0.0, 2.0e-4]), jnp.asarray([0.01, 0.02])

    def total(scale):
        return jnp.sum(B.render_balmer_series(wave, amp, dmu, sig, scale, flux_density="flambda", extra_sigma_ln=2.0e-4))

    value, grad = jax.jit(jax.value_and_grad(total))(1.3)
    np.testing.assert_allclose(grad, value / 1.3, rtol=1e-12)


# --- metallicity pre-sum ------------------------------------------------------------------

def test_metallicity_presum_equals_full_sum_in_float64(fake_ssp):
    ctx = build_model_context(_joint_config())
    rng = np.random.default_rng(3)
    n_met, n_age = ctx.host_basis_jax.rest_llambda.shape[:2]
    pix_basis = dataclasses.replace(
        ctx.host_basis_jax,
        rest_llambda=jnp.asarray(rng.uniform(0.1, 1.0, (n_met, n_age, 57))),
        rest_llambda_scale=2.5,
    )
    fixed = _fixed_metallicity_host_basis(ctx, {}, pix_basis)
    assert fixed.shape == (n_age, 57) and fixed.dtype == jnp.float64

    _, shared = _resolve_tied_metallicity(ctx, {})
    lgmet, scatter = _host_metallicity_parameters(ctx, {}, shared)
    lgmet_weights = _lgmet_weights(lgmet, scatter, ctx.host_basis_jax.ssp_lgmet)
    age_weights = jnp.asarray(rng.uniform(0.0, 1.0, n_age))
    host_weights = lgmet_weights[:, None] * age_weights[None, :]
    host_weights = host_weights / jnp.sum(host_weights)

    full = _contract_ssp_basis(host_weights, pix_basis.rest_llambda, ((0, 1), (0, 1)), 2.5)
    presum = _contract_ssp_basis(jnp.sum(host_weights, axis=0), fixed, (0, 0), 2.5)
    np.testing.assert_allclose(presum, full, rtol=1e-13)


@pytest.mark.parametrize("key", ["gal_lgmet", "gal_lgmet_scatter", "log_gal_lgmet_scatter", "nebular_zgas"])
def test_metallicity_presum_skipped_when_metallicity_is_sampled(fake_ssp, key):
    ctx = build_model_context(_joint_config(tied=True))
    assert _fixed_metallicity_host_basis(ctx, {key: dist.Normal(0.0, 1.0)}, ctx.spec_host_basis_jax) is None


def test_metallicity_presum_kept_with_untied_sampled_gas_metallicity(fake_ssp):
    ctx = build_model_context(_joint_config(tied=False))
    fixed = _fixed_metallicity_host_basis(ctx, {"nebular_zgas": dist.Normal(0.015, 0.004)}, ctx.spec_host_basis_jax)
    assert fixed is not None


def test_metallicity_presum_matches_full_contraction_in_the_joint_model(fake_ssp, monkeypatch):
    ctx = build_model_context(_joint_config())
    value, grad = _log_density_and_grad(ctx)
    original = sed_module._fixed_metallicity_host_basis

    def no_spectral_presum(context, prior_config, host_basis_jax=None):
        if host_basis_jax is not None and host_basis_jax is context.spec_host_basis_jax:
            return None
        return original(context, prior_config, host_basis_jax)

    monkeypatch.setattr(sed_module, "_fixed_metallicity_host_basis", no_spectral_presum)
    value_off, grad_off = _log_density_and_grad(ctx)
    # The stored basis is float32: the two summation orders agree to float32 rounding.
    assert np.isfinite(value)
    np.testing.assert_allclose(value, value_off, rtol=1e-7)
    assert np.linalg.norm(grad - grad_off) <= 1e-5 * np.linalg.norm(grad_off)


def test_joint_model_without_host(fake_ssp):
    ctx = build_model_context(_joint_config(fit_host=False))
    assert ctx.spec_host_basis_jax is None
    value, grad = _log_density_and_grad(ctx)
    assert np.isfinite(value) and np.all(np.isfinite(grad))


# --- nebular lines restricted to the spectral coverage -----------------------------------

def test_nebular_line_selection_keeps_lines_up_to_the_reach(fake_ssp):
    cfg = _joint_config()
    ctx = build_model_context(cfg)
    sigma_inst = _spectral_instrumental_sigma_ln(ctx)
    keep = _nebular_lines_reaching_spectrum(ctx, sigma_inst)
    ln_line = np.log(np.asarray(ctx.nebular_templates_jax.line_wave_a, dtype=float))
    wave = np.asarray(ctx.spec_wave_obs) / (1.0 + cfg.observation.redshift)
    sigma = np.sqrt((cfg.nebular.lines_width / (2.354820045 * C_KMS)) ** 2 + np.max(sigma_inst) ** 2)
    reach = -np.log1p(-_gal_velocity_allowance_kms(cfg) / C_KMS) + _NEBULAR_LINE_REACH_SIGMA * sigma
    inside = (ln_line > np.log(wave.min()) - reach) & (ln_line < np.log(wave.max()) + reach)
    assert keep is not None and 0 < keep.size < ln_line.size
    np.testing.assert_array_equal(keep, np.flatnonzero(inside))
    # Every dropped line is exactly zero on every pixel, even shifted by the full allowance.
    shift = -np.log1p(-_gal_velocity_allowance_kms(cfg) / C_KMS)
    dropped = ln_line[~inside]
    gap = np.min(np.abs(np.log(wave)[:, None] - dropped[None, :]), axis=0) - shift
    assert np.all(np.exp(-0.5 * (gap / sigma) ** 2) == 0.0)


def test_nebular_line_selection_off_for_sampled_width_or_redshift(fake_ssp):
    cfg = _joint_config()
    cfg.prior_config.nebular.lines_width = dist.Uniform(100.0, 500.0)
    ctx = build_model_context(cfg)
    assert _nebular_lines_reaching_spectrum(ctx, _spectral_instrumental_sigma_ln(ctx)) is None

    ctx = build_model_context(_joint_config())
    ctx.fit_config.observation.redshift_mode = "fit"  # selection is static only for a fixed redshift
    assert ctx.fit_config.observation.fits_redshift
    assert _nebular_lines_reaching_spectrum(ctx, _spectral_instrumental_sigma_ln(ctx)) is None


@pytest.mark.parametrize("prior", [dist.Uniform(-2.0e5, 2.0e5), dist.Cauchy(0.0, 100.0)])
def test_nebular_line_selection_off_for_wide_velocity_priors(fake_ssp, prior):
    cfg = _joint_config()
    cfg.prior_config.host.gal_v_kms = prior
    ctx = build_model_context(cfg)
    assert _nebular_lines_reaching_spectrum(ctx, _spectral_instrumental_sigma_ln(ctx)) is None


def test_nebular_velocity_allowance_follows_the_prior(fake_ssp):
    cfg = _joint_config()
    assert _gal_velocity_allowance_kms(cfg) == pytest.approx(50.0 * 150.0)
    cfg.prior_config.host.gal_v_kms = dist.Uniform(-300.0, 800.0)
    assert _gal_velocity_allowance_kms(cfg) == pytest.approx(800.0)
    cfg.galaxy.fit_host_kinematics = False
    assert _gal_velocity_allowance_kms(cfg) == 0.0


def test_nebular_line_selection_off_for_traced_inputs(fake_ssp):
    ctx = build_model_context(_joint_config())
    sigma_inst = _spectral_instrumental_sigma_ln(ctx)
    seen = []

    def traced(sigma):
        seen.append(_nebular_lines_reaching_spectrum(ctx, sigma))
        return sigma

    jax.make_jaxpr(traced)(jnp.asarray(sigma_inst))
    assert seen == [None]
    traced_ctx = dataclasses.replace(ctx, spec_wave_obs=jnp.asarray(ctx.spec_wave_obs))
    jax.make_jaxpr(lambda w: (seen.append(_nebular_lines_reaching_spectrum(
        dataclasses.replace(traced_ctx, spec_wave_obs=w), sigma_inst)), w)[1])(traced_ctx.spec_wave_obs)
    assert seen[-1] is None


def test_nebular_line_selection_leaves_the_joint_model_unchanged(fake_ssp, monkeypatch):
    ctx = build_model_context(_joint_config())
    value, grad = _log_density_and_grad(ctx)
    monkeypatch.setattr("jaxsedfit.model.joint_spectrum._nebular_lines_reaching_spectrum", lambda *a, **k: None)
    value_all, grad_all = _log_density_and_grad(ctx)
    assert value == value_all
    # Omitting zero-contribution lines can change the reduction order.
    # Keep exact log-density parity and bound each gradient in floating-point steps.
    assert np.isfinite(grad).all() and np.isfinite(grad_all).all()
    np.testing.assert_array_max_ulp(grad, grad_all, maxulp=2)


def test_batched_joint_log_density_with_host_and_nebular(tmp_path, monkeypatch):
    from test_batched import _spectral_configs

    from jaxsedfit.fitting.batched import BatchedContext, _share_line_tables

    configs = _share_line_tables(_spectral_configs(tmp_path, monkeypatch, True), None)
    for cfg in configs:
        cfg.galaxy.fit_host_kinematics = True
        cfg.nebular.enabled = True
    pad = [max(len(cfg.spectroscopy.wave_obs) for cfg in configs)]
    contexts = [build_model_context(cfg, spec_pad_to=pad) for cfg in configs]
    assert all(ctx.spec_host_basis_jax is not None for ctx in contexts)
    bctx = BatchedContext(contexts[:2])
    arrays, redshift = bctx.stack(contexts)
    batched_model = bctx.model()
    batched_lp = jax.jit(lambda params, a, z: log_density(batched_model, (a, z), {}, params)[0])
    for i, ctx in enumerate(contexts):
        def model(ctx=ctx):
            return grahsp_photometric_model(ctx, include_components=False)

        tr = trace(seed(model, i)).get_trace()
        params = {k: s["value"] for k, s in tr.items() if s["type"] == "sample" and not s["is_observed"]}
        expected = float(log_density(model, (), {}, params)[0])
        got = float(batched_lp(params, [a[i] for a in arrays], redshift[i]))
        assert np.isfinite(expected)
        # Per object the lines are restricted and the basis pre-summed; batched, both stay general.
        assert abs(got - expected) < 1e-6 * max(1.0, abs(expected))


# --- smooth-feature grid end points --------------------------------------------------------

def test_smooth_feature_grid_end_points_are_exact():
    for lo, hi in ((2953.7, 10734.21), (1234.5678, 98765.4321), (3000.0, 9000.0)):
        grid = np.asarray(_smooth_feature_grid(lo, hi, 2048))
        assert grid[0] == lo and grid[-1] == hi
        assert np.all(np.diff(grid) > 0)
        # A filter sampled exactly at the range ends sees the grid values there, not the zero fill.
        values = jnp.linspace(1.0, 2.0, 2048)
        ends = jnp.interp(jnp.asarray([lo, hi]), jnp.asarray(grid), values, left=0.0, right=0.0)
        np.testing.assert_allclose(ends, [1.0, 2.0])


def test_joint_model_with_nonzero_filter_edges(fake_ssp):
    # Curves that end at non-zero transmission: the extreme samples now count (a small correction).
    value, grad = _log_density_and_grad(build_model_context(_joint_config(edge_transmission=0.3)))
    assert np.isfinite(value) and np.all(np.isfinite(grad))
