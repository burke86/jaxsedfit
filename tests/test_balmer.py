"""Tests of the shared AGN Balmer continuum and high-order Balmer series (jaxsedfit.balmer)."""

from importlib import resources

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.handlers import seed, substitute, trace

from jaxsedfit.spectral.balmer import (
    BALMER_EDGE_A,
    BALMER_SERIES_CASE_B_RATIO,
    BALMER_SERIES_EDGE_DENSITY_PER_HBETA,
    BALMER_SERIES_LIMIT_A,
    BALMER_SERIES_N_MAX,
    BALMER_SERIES_UPPER_LEVELS,
    BALMER_SERIES_WAVE_A,
    HBETA_VACUUM_A,
    balmer_continuum,
    balmer_continuum_unbroadened,
    balmer_level,
    balmer_series_first_level,
    continuum_tied_series_anchor,
    render_balmer_series,
    render_balmer_series_direct,
)
from jaxsedfit.model.constants import NATIVE_BALMER_SERIES_SCALE
from jaxsedfit.model.line_profiles import _line_gaussians
from jaxsedfit.model.agn import _native_balmer_series
from jaxsedfit.spectral.defaults import DEFAULT_LINE_PRIOR_ROWS
from jaxsedfit.spectral.model import _broad_line_mask
from jaxsedfit.spectral.api import (
    SpectralComponentConfig,
    evaluate_joint_spectral_components,
    render_joint_feature_state,
)

C_KMS = 299792.458
FWHM_TO_SIGMA = 1.0 / 2.354820045
# Two-Gaussian broad H-beta profile in ln(wavelength): amplitudes, offsets, sigmas.
ANCHOR_AMP = np.array([1.0, 0.35])
ANCHOR_DMU = np.array([3.0e-4, -1.5e-3])
ANCHOR_SIG = np.array([2500.0, 7000.0]) * FWHM_TO_SIGMA / C_KMS
CASE_B_FROM_HEPSILON = np.sum(BALMER_SERIES_CASE_B_RATIO[BALMER_SERIES_UPPER_LEVELS >= 7])


def _fnu_to_line_flux(wave, fnu):
    """Integrate an f_nu density over wavelength: F = int f_nu c / lambda^2 dlambda."""
    return np.trapezoid(np.asarray(fnu) * C_KMS / np.square(wave), wave)


def _native_table():
    path = resources.files("jaxsedfit").joinpath("resources/templates/emission_line_table.formatted")
    return np.loadtxt(
        str(path), comments="#", dtype=[("name", "U32"), ("wave", "f8"), ("broad", "f8"), ("S2", "f8"), ("LINER", "f8")]
    )


def test_series_wavelengths_and_case_b_ratios():
    assert BALMER_SERIES_UPPER_LEVELS[-1] == BALMER_SERIES_N_MAX == 50
    np.testing.assert_allclose(BALMER_SERIES_LIMIT_A, 3647.05, atol=0.01)
    assert BALMER_EDGE_A == BALMER_SERIES_LIMIT_A
    np.testing.assert_allclose(HBETA_VACUUM_A, 4862.7, atol=0.1)
    levels = list(BALMER_SERIES_UPPER_LEVELS)
    np.testing.assert_allclose(BALMER_SERIES_WAVE_A[levels.index(6):levels.index(9)], [4102.9, 3971.2, 3890.2], atol=0.2)
    assert np.all(BALMER_SERIES_WAVE_A > BALMER_SERIES_LIMIT_A)
    assert BALMER_SERIES_WAVE_A[-1] - BALMER_SERIES_LIMIT_A < 6.0
    np.testing.assert_allclose(
        BALMER_SERIES_CASE_B_RATIO[: levels.index(11)], [0.468, 0.259, 0.159, 0.105, 0.0731, 0.0530]
    )
    np.testing.assert_allclose(0.105 / 0.0731, (9.0 / 8.0) ** 3, rtol=0.01)
    np.testing.assert_allclose(0.0731 / 0.0530, (10.0 / 9.0) ** 3, rtol=0.01)
    assert np.all(np.diff(BALMER_SERIES_CASE_B_RATIO) < 0.0)


def test_fft_rendering_matches_direct_sum_of_gaussians():
    wave = np.linspace(3300.0, 4500.0, 6000)
    for flux_density in ("fnu", "flambda"):
        for n_min in (6, 7):
            fast = np.asarray(
                render_balmer_series(wave, ANCHOR_AMP, ANCHOR_DMU, ANCHOR_SIG, 1.7, flux_density=flux_density, n_min=n_min)
            )
            direct = render_balmer_series_direct(
                wave, ANCHOR_AMP, ANCHOR_DMU, ANCHOR_SIG, 1.7, flux_density=flux_density, n_min=n_min
            )
            np.testing.assert_allclose(fast, direct, rtol=0.0, atol=2.0e-4 * direct.max())


def test_series_flux_is_case_b_times_scale_times_hbeta_flux():
    wave = np.geomspace(3000.0, 5600.0, 40000)
    series = np.asarray(render_balmer_series(wave, ANCHOR_AMP, ANCHOR_DMU, ANCHOR_SIG, 2.3))
    lnwave = np.log(wave)
    hbeta = sum(
        amp * np.exp(-0.5 * ((lnwave - np.log(HBETA_VACUUM_A) - dmu) / sig) ** 2)
        for amp, dmu, sig in zip(ANCHOR_AMP, ANCHOR_DMU, ANCHOR_SIG)
    )
    np.testing.assert_allclose(
        _fnu_to_line_flux(wave, series) / _fnu_to_line_flux(wave, hbeta), 2.3 * CASE_B_FROM_HEPSILON, rtol=2.0e-3
    )


def test_coarse_grids_conserve_flux():
    fine = np.geomspace(300.0, 6000.0, 600000)
    coarse = np.geomspace(100.0, 3.0e6, 1024)  # default SED rest grid, about 3000 km/s per pixel
    sigma = np.array([3000.0 * FWHM_TO_SIGMA / C_KMS])
    for render in (
        lambda w: render_balmer_series(w, [1.0], [0.0], sigma, flux_density="flambda"),
        lambda w: balmer_continuum(w, 1.0, 1.0, 1300.0),
    ):
        coarse_values = np.asarray(render(coarse))
        sel = (coarse > 300.0) & (coarse < 6000.0)
        np.testing.assert_allclose(
            np.trapezoid(coarse_values[sel], coarse[sel]), np.trapezoid(np.asarray(render(fine)), fine), rtol=2.0e-3
        )


def test_continuum_is_exactly_broadened_and_flux_conserving():
    wave = np.geomspace(300.0, 6000.0, 600000)
    sharp = np.asarray(balmer_continuum_unbroadened(wave, 1.0, 1.0))
    broad = np.asarray(balmer_continuum(wave, 1.0, 1.0, 2000.0))
    assert np.all(sharp[wave > BALMER_EDGE_A] == 0.0)
    np.testing.assert_allclose(float(balmer_continuum_unbroadened(BALMER_EDGE_A - 1.0e-6, 1.0, 1.0)), 1.0, rtol=1.0e-6)
    np.testing.assert_allclose(np.trapezoid(broad, wave), np.trapezoid(sharp, wave), rtol=2.0e-4)
    # Exactly half of a step survives at the edge for a symmetric kernel.
    np.testing.assert_allclose(np.interp(BALMER_EDGE_A, wave, broad), 0.5, rtol=0.03)
    # The edge leaks redward only within a few sigma.
    assert np.max(np.abs(broad[wave > BALMER_EDGE_A * np.exp(6 * 2000.0 / C_KMS)])) < 1.0e-6
    # Below the render grid the unbroadened shape is used, continuously.
    low = np.asarray(balmer_continuum(np.array([290.0, 299.9, 300.1, 310.0]), 1.0, 1.0, 2000.0))
    assert abs(low[1] - low[2]) < 1.0e-6
    assert np.all(np.isfinite(low))


def test_series_joins_the_balmer_continuum_at_the_edge():
    wave = np.linspace(3500.0, 3800.0, 6000)
    narrow = np.asarray(render_balmer_series(wave, [1.0], [0.0], [150.0 / C_KMS]))
    assert np.all(np.abs(narrow[wave < BALMER_SERIES_LIMIT_A - 10.0]) < 1.0e-6 * narrow.max())
    sigma = 3000.0 * FWHM_TO_SIGMA / C_KMS
    broad = np.asarray(render_balmer_series(wave, [1.0], [0.0], [sigma]))
    plateau = (wave > 3700.0) & (wave < 3760.0)
    assert np.ptp(broad[plateau]) / np.mean(broad[plateau]) < 0.05
    assert 0.3 < np.interp(BALMER_SERIES_LIMIT_A, wave, broad) / np.mean(broad[plateau]) < 0.7


def test_continuum_tied_series_is_continuous_at_the_limit():
    """Without H-beta, the series pseudo-continuum equals the continuum edge density (scale 1)."""
    np.testing.assert_allclose(BALMER_SERIES_EDGE_DENSITY_PER_HBETA, 1.8165e-3, rtol=1.0e-3)
    vel = 1300.0
    amp, dmu, sig = continuum_tied_series_anchor(3.0, vel)
    wave = np.linspace(3500.0, 3800.0, 6000)
    series = np.asarray(render_balmer_series(wave, amp, dmu, sig, 1.0, flux_density="flambda"))
    plateau = (wave > 3660.0) & (wave < 3720.0)
    np.testing.assert_allclose(np.mean(series[plateau]), 3.0, rtol=0.08)
    # The broadened continuum plus the series is continuous across the edge.
    total = series + np.asarray(balmer_continuum(wave, 3.0, 1.0, vel))
    assert np.max(np.abs(np.diff(total))) < 0.01 * 3.0


def test_series_starts_after_the_last_tabulated_broad_balmer_line():
    waves = [row["lambda"] for row in DEFAULT_LINE_PRIOR_ROWS]
    broad = _broad_line_mask([row["linename"] for row in DEFAULT_LINE_PRIOR_ROWS])
    assert balmer_series_first_level(waves, broad) == 7
    table = _native_table()
    native_broad = table["broad"] > 0
    assert max(balmer_level(w) or 0 for w, b in zip(table["wave"], native_broad) if b) == 5
    assert balmer_series_first_level(table["wave"], native_broad) == 6
    # A table with only H-beta still starts at H-delta: the native table, which
    # extrapolates H-beta and H-gamma to photometry, ends with H-gamma.
    assert balmer_series_first_level([4862.68], [1.0]) == 6


def test_native_series_continues_the_native_balmer_decrement():
    wave = np.geomspace(3000.0, 5600.0, 60000)
    line_wave = np.array([4340.0, 4861.0])
    line_blagn = np.array([0.25, 1.0])
    line_lumin = line_blagn * 3.0e35
    width = 4000.0
    series = np.asarray(_native_balmer_series(wave, line_wave, line_blagn, line_lumin, width, 1.0e30, 1300.0))
    hbeta = np.asarray(_line_gaussians(wave, line_wave[1:], line_lumin[1:], width))
    ratio = np.trapezoid(series, wave) / np.trapezoid(hbeta, wave)
    np.testing.assert_allclose(NATIVE_BALMER_SERIES_SCALE, 0.25 / 0.468)
    case_b_from_hdelta = np.sum(BALMER_SERIES_CASE_B_RATIO[BALMER_SERIES_UPPER_LEVELS >= 6])
    np.testing.assert_allclose(ratio, NATIVE_BALMER_SERIES_SCALE * case_b_from_hdelta, rtol=3.0e-3)
    # A custom table without broad H-beta ties the series to the continuum.
    tied = np.asarray(_native_balmer_series(wave, line_wave[:1], line_blagn[:1], line_lumin[:1], width, 1.0e30, 1300.0))
    assert np.all(np.isfinite(tied)) and np.max(tied) > 0.0


def _host_nebular_high_order_balmer_waves():
    grid = np.load(str(resources.files("jaxsedfit").joinpath("resources/nebular/nebular_lines.npz")), allow_pickle=True)
    names = [str(name) for name in grid["line_name"]]
    waves = np.asarray(grid["line_wave_a"], dtype=float)
    picked = {name: wave for name, wave in zip(names, waves) if name in {"H-10", "H-9", "H-8", "H-epsilon"}}
    assert len(picked) == 4
    return picked


def test_simulated_3646_4000_emission_is_counted_once():
    """Inject AGN and host emission between 3646 and 4000 A and check the total.

    The simulated spectrum has the AGN Balmer continuum, the AGN broad lines of
    the default table (H-beta, H-gamma, H-delta, ...), the AGN high-order series
    and host nebular narrow H-epsilon to H10 (passed as the external continuum,
    as in a joint fit). The rendered total must equal the sum of the injected
    pieces, each transition once.
    """
    wave = np.linspace(3000.0, 5600.0, 26000)
    window = (wave >= 3646.0) & (wave <= 4000.0)
    host_lines = _host_nebular_high_order_balmer_waves()
    host_sigma = 300.0 * FWHM_TO_SIGMA / C_KMS
    host_peak = {"H-epsilon": 0.05, "H-8": 0.04, "H-9": 0.03, "H-10": 0.02}
    host = sum(
        host_peak[name] * np.exp(-0.5 * (np.log(wave / line_wave) / host_sigma) ** 2)
        for name, line_wave in host_lines.items()
    )
    cfg = SpectralComponentConfig(use_lines=True, use_balmer_continuum=True, line_flux_scale_mjy=1.0)
    injected = {
        "spectral_balmer_norm": 0.2,
        "spectral_balmer_tau": 1.0,
        "spectral_balmer_vel": 1500.0,
        "spectral_balmer_series_scale": 2.5,
    }
    model = substitute(seed(evaluate_joint_spectral_components, jax.random.PRNGKey(4)), data=injected)
    out = model(wave, 0.0, host, config=cfg)
    state = out["state"]
    np.testing.assert_allclose(float(state["balmer_series_scale"]), 2.5)
    assert "balmer_series_hbeta_amp" in state

    table_waves = np.exp(np.asarray(state["line_ln_lambda0_per_component"]))
    broad = np.asarray(state["line_broad_mask_per_component"]) > 0
    for host_wave in host_lines.values():
        assert np.all(np.abs(table_waves / host_wave - 1.0) > 0.005)
    table_levels = {balmer_level(w, tolerance=5.0e-4) for w in table_waves} - {None}
    assert max(table_levels) == 6

    lnwave = np.log(wave)
    amps = np.asarray(state["line_amp_per_component"])
    mus = np.asarray(state["line_mu_per_component"])
    sigs = np.asarray(state["line_sig_per_component"])
    lines = sum(a * np.exp(-0.5 * ((lnwave - m) / s) ** 2) for a, m, s in zip(amps, mus, sigs))
    anchor = broad & (np.abs(table_waves / 4862.68 - 1.0) < 1.0e-4)
    series = render_balmer_series_direct(wave, amps[anchor], mus[anchor] - np.log(table_waves[anchor]), sigs[anchor], 2.5)
    continuum_only = np.asarray(out["balmer"]) - np.asarray(out["balmer_series"])
    expected_total = host + lines + continuum_only + series
    np.testing.assert_allclose(
        _fnu_to_line_flux(wave[window], np.asarray(out["total"])[window]),
        _fnu_to_line_flux(wave[window], expected_total[window]),
        rtol=1.0e-4,
    )
    hbeta_profile = sum(a * np.exp(-0.5 * ((lnwave - m) / s) ** 2) for a, m, s in zip(amps[anchor], mus[anchor], sigs[anchor]))
    np.testing.assert_allclose(
        _fnu_to_line_flux(wave, np.asarray(out["balmer_series"])) / _fnu_to_line_flux(wave, hbeta_profile),
        2.5 * CASE_B_FROM_HEPSILON,
        rtol=2.0e-3,
    )


def test_rerendered_feature_state_includes_the_series():
    wave = np.linspace(5000.0, 9000.0, 4000)
    cfg = SpectralComponentConfig(use_lines=True, use_balmer_continuum=True)
    out = seed(evaluate_joint_spectral_components, jax.random.PRNGKey(2))(wave, 0.7, np.zeros_like(wave), config=cfg)
    rendered = render_joint_feature_state(wave, 0.7, out["state"], config=cfg)
    np.testing.assert_allclose(np.asarray(rendered["balmer"]), np.asarray(out["balmer"]), rtol=1.0e-9, atol=1.0e-14)
    np.testing.assert_allclose(np.asarray(rendered["balmer_series"]), np.asarray(out["balmer_series"]), rtol=1.0e-9, atol=1.0e-14)
    assert float(np.max(out["balmer_series"])) > 0.0
    # The smooth-feature rendering (lines off) uses the same series.
    from dataclasses import replace

    smooth = render_joint_feature_state(wave, 0.7, out["state"], config=replace(cfg, use_lines=False))
    np.testing.assert_allclose(np.asarray(smooth["balmer_series"]), np.asarray(out["balmer_series"]), rtol=1.0e-9, atol=1.0e-14)


def _synthetic_fit(wave_obs, redshift, coverage_rest, steps=150):
    """Simulate a spectrum from the joint components and fit it back with MAP."""
    cfg = SpectralComponentConfig(use_lines=True, use_balmer_continuum=True, line_coverage_rest=coverage_rest)
    continuum = 1.0 * (wave_obs / 5000.0) ** 0.5

    def model(flux=None):
        out = evaluate_joint_spectral_components(wave_obs, redshift, continuum, config=cfg)
        numpyro.sample("obs", dist.Normal(out["total"], 0.02), obs=flux)
        return out

    truth = {"spectral_balmer_norm": 0.3, "spectral_balmer_tau": 1.0, "spectral_balmer_vel": 1500.0, "spectral_balmer_series_scale": 1.5}
    simulated = substitute(seed(model, jax.random.PRNGKey(0)), data=truth)()
    flux = np.asarray(simulated["total"]) + 0.02 * np.random.default_rng(1).normal(size=wave_obs.size)
    guide = numpyro.infer.autoguide.AutoDelta(model, init_loc_fn=numpyro.infer.init_to_median)
    svi = numpyro.infer.SVI(model, guide, numpyro.optim.Adam(5.0e-3), numpyro.infer.Trace_ELBO())
    result = svi.run(jax.random.PRNGKey(2), steps, flux=jnp.asarray(flux), progress_bar=False)
    fitted = substitute(seed(model, jax.random.PRNGKey(3)), data=guide.median(result.params))()
    return simulated, fitted, np.asarray(result.losses)


def test_high_redshift_spectrum_without_hbeta_ties_the_series_to_the_continuum():
    """z = 1.5, rest 1500-3800 A: no H-beta, so the series follows the Balmer continuum."""
    z = 1.5
    wave_obs = np.linspace(1500.0, 3800.0, 1500) * (1.0 + z)
    simulated, fitted, losses = _synthetic_fit(wave_obs, z, (1500.0, 3800.0))
    assert "balmer_series_hbeta_amp" not in simulated["state"]
    assert np.all(np.isfinite(losses)) and losses[-1] < losses[0]
    for out in (simulated, fitted):
        series = np.asarray(out["balmer_series"])
        assert np.all(np.isfinite(series)) and np.max(series) > 0.0
        assert np.all(np.isfinite(np.asarray(out["total"])))
    # Tied as designed: scale x continuum-tied anchor, in the continuum's f_nu shape.
    state = simulated["state"]
    rest = wave_obs / (1.0 + z)
    amp, dmu, sig = continuum_tied_series_anchor(state["balmer_norm"], state["balmer_vel"])
    expected = np.asarray(render_balmer_series(rest, amp, dmu, sig, 1.5, flux_density="flambda")) * (rest / 3000.0) ** 2
    np.testing.assert_allclose(np.asarray(simulated["balmer_series"]), expected, rtol=1.0e-9, atol=1.0e-12)


def test_series_is_benign_when_the_balmer_edge_is_outside_the_spectrum():
    """z = 2.5, rest 1100-2600 A: neither H-beta nor the edge region is covered."""
    z = 2.5
    wave_obs = np.linspace(1100.0, 2600.0, 1200) * (1.0 + z)
    cfg = SpectralComponentConfig(use_lines=True, use_balmer_continuum=True, line_coverage_rest=(1100.0, 2600.0))

    def total(params):
        out = substitute(seed(evaluate_joint_spectral_components, jax.random.PRNGKey(0)), data=params)(
            wave_obs, z, np.ones_like(wave_obs), config=cfg
        )
        return jnp.sum(out["total"]), out

    params = {"spectral_balmer_norm": 0.3, "spectral_balmer_tau": 1.0, "spectral_balmer_vel": 1500.0, "spectral_balmer_series_scale": 1.0}
    value, out = total(params)
    assert np.all(np.asarray(out["balmer_series"]) == 0.0)
    assert np.isfinite(float(value))
    grads = jax.grad(lambda p: total(p)[0])(params)
    assert all(np.isfinite(float(g)) for g in grads.values())
    assert abs(float(grads["spectral_balmer_series_scale"])) < 1.0e-9


def test_photometric_model_with_balmer_series_is_finite_and_continuous_at_high_redshift(monkeypatch):
    from test_model_assembly import _cfg, _patch_ssp

    from jaxsedfit.config import EmissionLineTemplate, FilterCurve, FilterSet
    from jaxsedfit.model.sed import grahsp_photometric_model
    from jaxsedfit.context.build import build_model_context

    _patch_ssp(monkeypatch)
    names = ["b1", "b2", "b3", "b4"]
    centers = [6000.0, 9000.0, 12500.0, 16000.0]
    fluxes = {}
    for z in (2.4, 2.4005):
        cfg = _cfg(fit_host=False, fit_balmer_continuum=True, n_wave=1024)
        cfg.observation.redshift = z
        cfg.agn.emission_line_template = EmissionLineTemplate()
        cfg.photometry.filter_names = names
        cfg.photometry.fluxes = [1.0] * 4
        cfg.photometry.errors = [0.1] * 4
        cfg.filters = FilterSet(
            curves=[FilterCurve(name=n, wave=[0.8 * c, c, 1.2 * c], transmission=[0.0, 1.0, 0.0]) for n, c in zip(names, centers)]
        )
        context = build_model_context(cfg)
        tr = trace(seed(lambda: grahsp_photometric_model(context, include_components=True), 0)).get_trace()
        balmer = np.asarray(tr["balmer_rest_sed"]["value"])
        assert np.all(np.isfinite(balmer)) and np.max(balmer) > 0.0
        fluxes[z] = np.asarray(tr["pred_fluxes"]["value"])
        assert np.all(np.isfinite(fluxes[z]))
    np.testing.assert_allclose(fluxes[2.4], fluxes[2.4005], rtol=2.0e-3)


def test_continuum_and_series_trace_under_jit_with_traced_parameters():
    """The standalone model passes the temperature as an array; every parameter may be traced."""
    wave = np.linspace(3000.0, 4200.0, 500)

    @jax.jit
    def run(norm, tau, vel, te, scale):
        amp, dmu, sig = continuum_tied_series_anchor(norm, vel)
        return balmer_continuum(wave, norm, tau, vel, te=te) + render_balmer_series(
            wave, amp, dmu, sig, scale, flux_density="flambda"
        )

    out = np.asarray(run(1.0, 1.0, 1300.0, jnp.asarray(15000.0), 1.2))
    assert np.all(np.isfinite(out)) and np.max(out) > 0.0
