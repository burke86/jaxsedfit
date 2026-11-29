"""Tests of the AGN high-order Balmer series (jaxsedfit.balmer_series)."""

from importlib import resources

import jax
import numpy as np
from numpyro.handlers import seed, substitute, trace

from jaxsedfit.balmer_series import (
    BALMER_SERIES_CASE_B_RATIO,
    BALMER_SERIES_LIMIT_A,
    BALMER_SERIES_N_MAX,
    BALMER_SERIES_UPPER_LEVELS,
    BALMER_SERIES_WAVE_A,
    HBETA_VACUUM_A,
    NATIVE_BALMER_SERIES_N_MIN,
    SPECTRAL_BALMER_SERIES_N_MIN,
    balmer_wavelength_vacuum,
    render_balmer_series,
    render_balmer_series_direct,
)
from jaxsedfit.model import (
    NATIVE_BALMER_SERIES_SCALE,
    _balmer_continuum_jax as native_balmer_continuum,
    _line_gaussians,
    _native_balmer_series,
)
from jaxsedfit.spectral_defaults import DEFAULT_LINE_PRIOR_ROWS
from jaxsedfit.spectroscopy import SpectralComponentConfig, evaluate_joint_spectral_components

C_KMS = 299792.458
FWHM_TO_SIGMA = 1.0 / 2.354820045
# Two-Gaussian broad H-beta profile in ln(wavelength): amplitudes, offsets, sigmas.
ANCHOR_AMP = np.array([1.0, 0.35])
ANCHOR_DMU = np.array([3.0e-4, -1.5e-3])
ANCHOR_SIG = np.array([2500.0, 7000.0]) * FWHM_TO_SIGMA / C_KMS


def _fnu_to_line_flux(wave, fnu):
    """Integrate an f_nu density (per unit frequency) over wavelength: F = int f_nu c / lambda^2 dlambda."""
    return np.trapezoid(np.asarray(fnu) * C_KMS / np.square(wave), wave)


def _balmer_level(wave_a, tolerance=0.002):
    """Return the upper level of the Balmer line at ``wave_a`` (vacuum or air), or None."""
    levels = np.arange(3, 200)
    rel = np.abs(balmer_wavelength_vacuum(levels) / float(wave_a) - 1.0)
    best = int(np.argmin(rel))
    return int(levels[best]) if rel[best] < tolerance else None


def test_series_wavelengths_and_case_b_ratios():
    assert BALMER_SERIES_UPPER_LEVELS[0] == NATIVE_BALMER_SERIES_N_MIN == 6
    assert BALMER_SERIES_UPPER_LEVELS[-1] == BALMER_SERIES_N_MAX == 50
    np.testing.assert_allclose(BALMER_SERIES_LIMIT_A, 3647.05, atol=0.01)
    np.testing.assert_allclose(HBETA_VACUUM_A, 4862.7, atol=0.1)
    # H-delta, H-epsilon, H8 vacuum wavelengths.
    np.testing.assert_allclose(BALMER_SERIES_WAVE_A[:3], [4102.9, 3971.2, 3890.2], atol=0.2)
    # Every line lies redward of the limit, and n_max sits within 6 A of it.
    assert np.all(BALMER_SERIES_WAVE_A > BALMER_SERIES_LIMIT_A)
    assert BALMER_SERIES_WAVE_A[-1] - BALMER_SERIES_LIMIT_A < 6.0
    np.testing.assert_allclose(BALMER_SERIES_CASE_B_RATIO[:5], [0.259, 0.159, 0.105, 0.0731, 0.0530])
    # The n^-3 continuation reproduces the tabulated H8/H9 and H9/H10 to 1%.
    np.testing.assert_allclose(0.105 / 0.0731, (9.0 / 8.0) ** 3, rtol=0.01)
    np.testing.assert_allclose(0.0731 / 0.0530, (10.0 / 9.0) ** 3, rtol=0.01)
    assert np.all(np.diff(BALMER_SERIES_CASE_B_RATIO) < 0.0)


def test_fft_rendering_matches_direct_sum_of_gaussians():
    wave = np.linspace(3300.0, 4500.0, 6000)
    for flux_density in ("fnu", "flambda"):
        for n_min in (SPECTRAL_BALMER_SERIES_N_MIN, NATIVE_BALMER_SERIES_N_MIN):
            fast = np.asarray(
                render_balmer_series(
                    wave, ANCHOR_AMP, ANCHOR_DMU, ANCHOR_SIG, 1.7, flux_density=flux_density, n_min=n_min
                )
            )
            direct = render_balmer_series_direct(
                wave, ANCHOR_AMP, ANCHOR_DMU, ANCHOR_SIG, 1.7, flux_density=flux_density, n_min=n_min
            )
            np.testing.assert_allclose(fast, direct, rtol=0.0, atol=2.0e-4 * direct.max())


def test_series_flux_is_case_b_times_scale_times_hbeta_flux():
    wave = np.geomspace(3000.0, 5600.0, 40000)
    scale = 2.3
    series = np.asarray(render_balmer_series(wave, ANCHOR_AMP, ANCHOR_DMU, ANCHOR_SIG, scale))
    lnwave = np.log(wave)
    hbeta = sum(
        amp * np.exp(-0.5 * ((lnwave - np.log(HBETA_VACUUM_A) - dmu) / sig) ** 2)
        for amp, dmu, sig in zip(ANCHOR_AMP, ANCHOR_DMU, ANCHOR_SIG)
    )
    expected = scale * np.sum(BALMER_SERIES_CASE_B_RATIO[BALMER_SERIES_UPPER_LEVELS >= 7])
    np.testing.assert_allclose(
        _fnu_to_line_flux(wave, series) / _fnu_to_line_flux(wave, hbeta), expected, rtol=2.0e-3
    )


def test_coarse_grids_conserve_the_series_flux():
    fine = np.geomspace(3000.0, 5600.0, 200000)
    coarse = np.geomspace(100.0, 3.0e6, 1024)  # default SED rest grid, about 3000 km/s per pixel
    sigma = np.array([3000.0 * FWHM_TO_SIGMA / C_KMS])
    fine_series = np.asarray(render_balmer_series(fine, [1.0], [0.0], sigma, flux_density="flambda"))
    coarse_series = np.asarray(render_balmer_series(coarse, [1.0], [0.0], sigma, flux_density="flambda"))
    np.testing.assert_allclose(
        np.trapezoid(coarse_series, coarse), np.trapezoid(fine_series, fine), rtol=1.0e-3
    )


def test_series_joins_the_balmer_continuum_at_the_edge_without_overlap():
    wave = np.linspace(3500.0, 3750.0, 5000)
    # Unbroadened, the continuum stops at 3646 A and the series starts above the limit.
    continuum = np.asarray(native_balmer_continuum(wave, 1.0, 15000.0, 1.0, 1.0e-3))
    narrow = np.asarray(render_balmer_series(wave, [1.0], [0.0], [150.0 / C_KMS]))
    assert np.all(continuum[wave > 3646.0] == 0.0)
    assert np.all(np.abs(narrow[wave < BALMER_SERIES_LIMIT_A - 10.0]) < 1.0e-6 * narrow.max())
    # Broadened, the blended high-n lines form a smooth pseudo-continuum up to the edge.
    sigma = 3000.0 * FWHM_TO_SIGMA / C_KMS
    broad = np.asarray(render_balmer_series(wave, [1.0], [0.0], [sigma]))
    plateau = (wave > 3700.0) & (wave < 3760.0)
    ripple = np.ptp(broad[plateau]) / np.mean(broad[plateau])
    assert ripple < 0.05
    edge_value = np.interp(BALMER_SERIES_LIMIT_A, wave, broad)
    assert 0.3 < edge_value / np.mean(broad[plateau]) < 0.7


def test_series_starts_after_the_last_tabulated_broad_balmer_line():
    spectral_broad_levels = {
        _balmer_level(row["lambda"])
        for row in DEFAULT_LINE_PRIOR_ROWS
        if str(row["linename"]).endswith("_br")
    } - {None}
    assert max(spectral_broad_levels) == SPECTRAL_BALMER_SERIES_N_MIN - 1
    table = resources.files("jaxsedfit").joinpath("resources/templates/emission_line_table.formatted")
    rows = np.loadtxt(str(table), comments="#", dtype=[("name", "U32"), ("wave", "f8"), ("broad", "f8"), ("S2", "f8"), ("LINER", "f8")])
    native_levels = {
        _balmer_level(row["wave"]) for row in rows if row["broad"] > 0 and row["name"].startswith("H")
    } - {None}
    assert max(native_levels) == NATIVE_BALMER_SERIES_N_MIN - 1


def test_native_series_continues_the_native_balmer_decrement():
    wave = np.geomspace(3000.0, 5600.0, 60000)
    line_wave = np.array([4340.0, 4861.0])
    line_lumin = np.array([0.25, 1.0]) * 3.0e35
    width = 4000.0
    series = np.asarray(_native_balmer_series(wave, line_wave, line_lumin, width))
    hbeta = np.asarray(_line_gaussians(wave, line_wave[1:], line_lumin[1:], width))
    ratio = np.trapezoid(series, wave) / np.trapezoid(hbeta, wave)
    np.testing.assert_allclose(NATIVE_BALMER_SERIES_SCALE, 0.25 / 0.468)
    np.testing.assert_allclose(ratio, NATIVE_BALMER_SERIES_SCALE * np.sum(BALMER_SERIES_CASE_B_RATIO), rtol=3.0e-3)
    # A custom table without H-beta has no anchor, so no series.
    assert np.all(np.asarray(_native_balmer_series(wave, line_wave[:1], line_lumin[:1], width)) == 0.0)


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
    tr = trace(model).get_trace(wave, 0.0, host, config=cfg)
    out = model(wave, 0.0, host, config=cfg)
    state = out["state"]
    assert "spectral_balmer_series_scale" in tr
    np.testing.assert_allclose(float(state["balmer_series_scale"]), 2.5)

    # No AGN narrow line sits on a host high-order Balmer line, and no AGN line
    # of the table sits on a series line.
    table_waves = np.exp(np.asarray(state["line_ln_lambda0_per_component"]))
    broad = np.asarray(state["line_broad_mask_per_component"]) > 0
    for host_wave in host_lines.values():
        assert np.all(np.abs(table_waves / host_wave - 1.0) > 0.005)
    table_levels = {_balmer_level(table_wave, tolerance=5.0e-4) for table_wave in table_waves} - {None}
    assert max(table_levels) == 6
    assert np.any(broad & (np.abs(table_waves / 4102.89 - 1.0) < 1.0e-4))

    # Independent reconstruction of every injected piece.
    lnwave = np.log(wave)
    amps = np.asarray(state["line_amp_per_component"])
    mus = np.asarray(state["line_mu_per_component"])
    sigs = np.asarray(state["line_sig_per_component"])
    lines = sum(a * np.exp(-0.5 * ((lnwave - m) / s) ** 2) for a, m, s in zip(amps, mus, sigs))
    hbeta = np.abs(table_waves / 4862.68 - 1.0) < 1.0e-4
    anchor = hbeta & broad
    series = render_balmer_series_direct(
        wave,
        amps[anchor],
        mus[anchor] - np.log(table_waves[anchor]),
        sigs[anchor],
        2.5,
    )
    continuum_only = np.asarray(out["balmer"]) - np.asarray(out["balmer_series"])
    expected_total = host + lines + continuum_only + series
    np.testing.assert_allclose(
        _fnu_to_line_flux(wave[window], np.asarray(out["total"])[window]),
        _fnu_to_line_flux(wave[window], expected_total[window]),
        rtol=1.0e-4,
    )
    # The series flux is 2.5 x case B (n >= 7) x the broad H-beta flux: it does
    # not repeat H-delta, which the fitted broad lines already contain.
    hbeta_profile = sum(
        a * np.exp(-0.5 * ((lnwave - m) / s) ** 2) for a, m, s in zip(amps[anchor], mus[anchor], sigs[anchor])
    )
    np.testing.assert_allclose(
        _fnu_to_line_flux(wave, np.asarray(out["balmer_series"])) / _fnu_to_line_flux(wave, hbeta_profile),
        2.5 * np.sum(BALMER_SERIES_CASE_B_RATIO[1:]),
        rtol=2.0e-3,
    )


def test_series_needs_the_balmer_continuum_and_broad_hbeta():
    wave = np.linspace(3300.0, 5200.0, 2000)
    no_balmer = SpectralComponentConfig(use_lines=True, use_balmer_continuum=False)
    tr = trace(seed(evaluate_joint_spectral_components, jax.random.PRNGKey(0))).get_trace(
        wave, 0.0, np.ones_like(wave), config=no_balmer
    )
    assert "spectral_balmer_series_scale" not in tr
    # A table without broad H-beta (spectrum blueward of H-beta) has no anchor.
    no_hbeta = SpectralComponentConfig(
        use_lines=True, use_balmer_continuum=True, line_coverage_rest=(3300.0, 4600.0)
    )
    tr = trace(seed(evaluate_joint_spectral_components, jax.random.PRNGKey(0))).get_trace(
        wave, 0.0, np.ones_like(wave), config=no_hbeta
    )
    assert "spectral_balmer_series_scale" not in tr
    assert "spectral_balmer_norm" in tr


def test_rerendered_feature_state_includes_the_series():
    from jaxsedfit.spectroscopy import render_joint_feature_state

    wave = np.linspace(5000.0, 9000.0, 4000)
    cfg = SpectralComponentConfig(use_lines=True, use_balmer_continuum=True)
    out = seed(evaluate_joint_spectral_components, jax.random.PRNGKey(2))(wave, 0.7, np.zeros_like(wave), config=cfg)
    rendered = render_joint_feature_state(wave, 0.7, out["state"], config=cfg)
    np.testing.assert_allclose(np.asarray(rendered["balmer"]), np.asarray(out["balmer"]), rtol=1.0e-9, atol=1.0e-14)
    np.testing.assert_allclose(
        np.asarray(rendered["balmer_series"]), np.asarray(out["balmer_series"]), rtol=1.0e-9, atol=1.0e-14
    )
    assert float(np.max(out["balmer_series"])) > 0.0
