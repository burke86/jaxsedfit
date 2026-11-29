"""Matched-SSP gold test: the jaxsedfit delayed host model against CIGALE v2025.1 sfhdelayed + bc03.

Both codes use the same BC03 SSPs (Chabrier IMF, Z = 0.02) exported from CIGALE, so any
difference comes from how each code turns an SFH into a spectrum, a surviving stellar mass
and an SFR. CIGALE sums the SFH on a 1 Myr grid. jaxsedfit integrates the delayed SFH
exactly over logarithmic SSP age bins. The fixture comes from
``tests/fixtures/generate_cigale_bc03_gold.py``.
"""

from pathlib import Path
from types import SimpleNamespace

import h5py
import jax
import numpy as np
import pytest
from numpyro import handlers

import jaxsedfit.context.ssp as preload
from jaxsedfit.config import AGNConfig, FilterCurve, FilterSet, GalaxyConfig, NebularConfig
from jaxsedfit.model.stellar import _build_delayed_host
from jaxsedfit.context.ssp import _lnu_lsun_per_hz_to_llambda_w_per_a_np
from jaxsedfit.context.build import build_model_context
from jaxsedfit.simulation import simulation_config

jax.config.update("jax_enable_x64", True)

REFERENCE = Path(__file__).parent / "fixtures" / "cigale_v2025_1_bc03_reference.npz"
# Every fifth node of the dense 0.01 dex fixture grid is a node of the 0.05 dex grid of
# the public DSPS FSPS file used in production fits.
AGE_STRIDES = {"dense_0p01dex": 1, "production_0p05dex": 5}


@pytest.fixture(scope="module")
def gold():
    with np.load(REFERENCE) as data:
        yield {key: np.asarray(data[key]) for key in data.files}


def _ssp(gold, stride, with_table=True):
    idx = np.arange(0, gold["ssp_lg_age_gyr"].size, stride)
    return SimpleNamespace(
        ssp_lgmet=np.asarray([np.log10(float(gold["metallicity"]))]),
        ssp_lg_age_gyr=gold["ssp_lg_age_gyr"][idx],
        ssp_wave=gold["wave_a"],
        ssp_flux=gold["ssp_lnu_lsun_per_hz"].astype(float)[None, idx],
        ssp_surviving_mstar=gold["ssp_surviving_mstar"][None, idx] if with_table else None,
    )


def _context(monkeypatch, ssp, name):
    monkeypatch.setattr(preload, "_load_ssp_templates", lambda fn: ssp)
    monkeypatch.setattr(preload, "_SSP_DATA_CACHE", {})
    # The host-basis cache key holds the SSP flux array's memory address, and each test
    # builds a new array that can reuse a freed array's address. Without this reset a test
    # can get the basis (and surviving-mass table) of an earlier test.
    monkeypatch.setattr(preload, "_HOST_BASIS_CACHE", {})
    filters = FilterSet(curves=[FilterCurve(name="f1", wave=[3000.0, 4000.0, 5000.0], transmission=[0.0, 1.0, 0.0])])
    cfg = simulation_config(
        ["f1"],
        redshift=0.01,  # t_obs = 13.3 Gyr leaves room for the 12 Gyr case
        filters=filters,
        galaxy=GalaxyConfig(
            dsps_ssp_fn=name,
            rest_wave_min=912.0,
            rest_wave_max=30000.0,
            n_wave=1024,
            stellar_metallicity=0.02,
            ssp_solar_metallicity=0.02,
            ssp_imf="chabrier_2003",
            use_energy_balance=False,
        ),
        nebular=NebularConfig(enabled=False),
        agn=AGNConfig(fit_agn=False),
    )
    return build_model_context(cfg), cfg.prior_config.to_mapping()


def _host_state(ctx, prior, age_myr, tau_myr):
    data = {
        "log_stellar_mass": 10.0,
        "log_sfh_age_gyr": np.log(age_myr / 1.0e3),
        "log_sfh_tau_gyr": np.log(tau_myr / 1.0e3),
    }
    run = handlers.substitute(handlers.seed(lambda: _build_delayed_host(ctx, prior, full_output=False), 0), data=data)
    return run()


def _cigale_discrete_sfh(age_myr, tau_myr):
    """CIGALE v2025.1 sfhdelayed with normalise=True: SFR on a 1 Myr formation-time grid."""
    t = np.arange(age_myr, dtype=float)
    sfr = t * np.exp(-t / tau_myr) / tau_myr**2
    return sfr / (np.sum(sfr) * 1.0e6)


@pytest.mark.parametrize("grid", sorted(AGE_STRIDES))
def test_stellar_spectrum_matches_cigale_bc03(gold, monkeypatch, grid):
    ctx, prior = _context(monkeypatch, _ssp(gold, AGE_STRIDES[grid]), f"bc03_{grid}.h5")
    wave = np.asarray(ctx.rest_wave)
    inside = (wave >= gold["wave_a"][0]) & (wave <= gold["wave_a"][-1])
    optical_nir = inside & (wave >= 3000.0) & (wave <= 25000.0)
    for k, (age, tau) in enumerate(gold["cases_myr"]):
        state = _host_state(ctx, prior, float(age), float(tau))
        # Both spectra per solar mass formed (CIGALE's normalise=True).
        actual = np.asarray(state["host_rest"]) / float(state["formed_mass"])
        cigale = _lnu_lsun_per_hz_to_llambda_w_per_a_np(gold["wave_a"], gold["cigale_lnu_lsun_per_hz"][k])
        expected = np.interp(wave, gold["wave_a"], cigale)
        dex = np.log10(actual[inside] / expected[inside])
        dex_optical_nir = np.log10(actual[optical_nir] / expected[optical_nir])
        case = f"age={age} Myr, tau={tau} Myr"
        assert abs(np.median(dex)) < 2.0e-3, case
        assert np.max(np.abs(dex)) < 1.0e-2, case
        assert np.max(np.abs(dex_optical_nir)) < 3.0e-3, case


@pytest.mark.parametrize("grid", sorted(AGE_STRIDES))
def test_surviving_stellar_mass_matches_cigale_m_star(gold, monkeypatch, grid):
    ctx, prior = _context(monkeypatch, _ssp(gold, AGE_STRIDES[grid]), f"bc03_{grid}.h5")
    for k, (age, tau) in enumerate(gold["cases_myr"]):
        state = _host_state(ctx, prior, float(age), float(tau))
        expected = gold["cigale_m_star"][k] / gold["cigale_integrated"][k]
        assert float(state["surviving_mass_fraction"]) == pytest.approx(expected, rel=1.0e-3), (age, tau)
        assert float(state["formed_mass"]) * float(state["surviving_mass_fraction"]) == pytest.approx(1.0e10, rel=1e-12)


def test_current_sfr_matches_cigale_up_to_its_1_myr_grid(gold, monkeypatch):
    """jaxsedfit's SFR is the exact delayed SFR at the observation time.

    CIGALE's ``sfh.sfr`` is the last element of its 1 Myr SFH, SFR(age - 1 Myr), normalized
    by a 1 Myr Riemann sum. The test first reproduces CIGALE's numbers from that recipe, then
    shows jaxsedfit equals the continuous limit of the same recipe.
    """
    ctx, prior = _context(monkeypatch, _ssp(gold, 5), "bc03_sfr.h5")
    for k, (age, tau) in enumerate(gold["cases_myr"]):
        age, tau = float(age), float(tau)
        discrete = _cigale_discrete_sfh(int(age), tau)
        assert discrete[-1] == pytest.approx(gold["cigale_sfr"][k], rel=1e-10)
        assert np.mean(discrete[-100:]) == pytest.approx(gold["cigale_sfr100"][k], rel=1e-10)

        state = _host_state(ctx, prior, age, tau)
        actual = float(state["current_sfr"]) / float(state["formed_mass"])
        x = age / tau
        exact = age * np.exp(-x) / tau**2 / (1.0 - np.exp(-x) * (1.0 + x)) / 1.0e6  # yr^-1 per formed Msun
        assert actual == pytest.approx(exact, rel=1e-6)
        # The two asserts above pin the whole difference on CIGALE's 1 Myr grid: the
        # SFR one step before the observation and the Riemann-sum normalization.
        assert abs(np.log10(actual / gold["cigale_sfr"][k])) < 4.0e-3


def test_dsps_imf_calibration_overstates_bc03_surviving_mass(gold, monkeypatch):
    """Without the library's own table, the FSPS-calibrated DSPS function is used.

    For BC03 that function gives 0.01-0.05 dex more surviving mass per formed mass, which is
    why a non-FSPS SSP file should carry ``ssp_surviving_mstar``.
    """
    ctx, prior = _context(monkeypatch, _ssp(gold, 5, with_table=False), "bc03_no_table.h5")
    offsets = []
    for k, (age, tau) in enumerate(gold["cases_myr"]):
        state = _host_state(ctx, prior, float(age), float(tau))
        offsets.append(np.log10(float(state["surviving_mass_fraction"]) / gold["cigale_m_star"][k]))
    assert 0.01 < min(offsets) and max(offsets) < 0.06


def test_ssp_surviving_mstar_is_read_from_the_hdf5_file(tmp_path, monkeypatch):
    path = tmp_path / "ssp.h5"
    with h5py.File(path, "w") as handle:
        handle["ssp_surviving_mstar"] = np.full((2, 3), 0.6)
    monkeypatch.setattr(
        preload,
        "_load_ssp_templates",
        lambda fn: SimpleNamespace(
            ssp_lgmet=np.array([-2.0, -1.7]),
            ssp_lg_age_gyr=np.array([-2.0, -1.0, 0.0]),
            ssp_wave=np.array([1000.0, 2000.0]),
            ssp_flux=np.ones((2, 3, 2)),
        ),
    )
    monkeypatch.setattr(preload, "_SSP_DATA_CACHE", {})
    data = preload.load_cached_ssp_data(str(path))
    np.testing.assert_array_equal(data.ssp_surviving_mstar, np.full((2, 3), 0.6))
    np.testing.assert_array_equal(preload._ssp_surviving_fraction(data, "kroupa_2001"), np.full((2, 3), 0.6))

    data.ssp_surviving_mstar = np.full((3, 2), 0.6)
    with pytest.raises(ValueError, match="shape"):
        preload._ssp_surviving_fraction(data, "kroupa_2001")
    data.ssp_surviving_mstar = np.full((2, 3), 1.2)
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        preload._ssp_surviving_fraction(data, "kroupa_2001")


def test_host_basis_cache_separates_libraries_with_and_without_surviving_table(gold):
    """The host-basis cache is keyed by content, so a table-less library never reuses a tabulated one."""
    rest_wave = np.geomspace(912.0, 30000.0, 256)
    with_table = _ssp(gold, 5)
    without_table = _ssp(gold, 5, with_table=False)
    # Share one flux array, so the two libraries also share its memory address.
    without_table.ssp_flux = with_table.ssp_flux
    as_data = lambda ssp: preload.SSPData(  # noqa: E731
        ssp_lgmet=ssp.ssp_lgmet,
        ssp_lg_age_gyr=ssp.ssp_lg_age_gyr,
        ssp_wave=ssp.ssp_wave,
        ssp_flux=ssp.ssp_flux,
        ssp_surviving_mstar=ssp.ssp_surviving_mstar,
    )
    tabulated = preload._build_host_basis(rest_wave, as_data(with_table)).surviving_frac_by_age
    calibrated = preload._build_host_basis(rest_wave, as_data(without_table)).surviving_frac_by_age
    np.testing.assert_allclose(np.ravel(tabulated), np.ravel(with_table.ssp_surviving_mstar))
    assert not np.allclose(np.asarray(tabulated), np.asarray(calibrated))
