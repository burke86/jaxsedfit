"""Synthetic AGN tests for single-object Laplace starts."""
import json
from types import SimpleNamespace

import h5py
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
import numpy as np
import pytest

from jaxsedfit import JAXSEDFit
from jaxsedfit.fitting import core
from jaxsedfit.fitting.refinement import LaplaceRefiner
from jaxsedfit.fitting.dust_starts import dust_start, photometry_starts
from test_io import _minimal_config


def make_fit(monkeypatch, chi, width):
    def model(context, **kwargs):
        numpyro.sample("log_hot_lam", dist.Uniform(jnp.log(1.), jnp.log(5.5)))
        numpyro.sample("hot_width", dist.Uniform(.2, .65))
        numpyro.sample("log_hot_fcov", dist.Uniform(-4., 1.))
        numpyro.sample("log_stellar_mass", dist.Normal(10., 2.))
        numpyro.sample("log_agn_amp", dist.Normal(100., 3.))
        numpyro.sample("log_agn_systematics_width", dist.Normal(jnp.log(width), .4))
        numpyro.deterministic("sed_reduced_chi2", jnp.array(chi))

    monkeypatch.setattr(core, "grahsp_photometric_model", model)
    monkeypatch.setattr(core, "build_model_context", lambda cfg: SimpleNamespace(mw_ebv=0.))
    return JAXSEDFit(_minimal_config())


@pytest.mark.parametrize("chi,width,count", [(5., .1, 4), (6., .1, 6), (1., .7, 6)])
def test_dust_starts(monkeypatch, tmp_path, chi, width, count):
    fit = make_fit(monkeypatch, chi, width)
    fit.fit_laplace(steps=2, staged=False, num_samples=10, progress_bar=False)
    records = fit.map_result["starts"]
    json.dumps(records)
    assert len(records) == count
    assert all(r["certified"] for r in records)
    assert len(set(r["seed"] for r in records[:4])) == 4
    assert [r["steps"] for r in records[:4]] == [2, 2, 0, 0]
    assert all("adam_loss" not in r for r in records[2:])
    for key in ("log_hot_lam", "log_agn_amp", "log_stellar_mass"):
        assert records[2]["initial_values"][key] != records[3]["initial_values"][key]
    assert fit.map_result["best_start"] == np.argmin([r["loss"] for r in records])
    if count > 4:
        assert records[4]["parent_start"] == records[5]["parent_start"] < 4
        assert "log_agn_amp" not in records[4]["initial_values"]
    with h5py.File(fit.save(tmp_path), "r") as handle:
        assert fit._read_hdf5_node(handle, "map_starts")["starts"] == records


def test_dust_start_respects_narrow_support():
    def model():
        numpyro.sample("hot_lam", dist.Uniform(3., 4.))
        numpyro.sample("log_hot_width", dist.Uniform(-1., 0.))
    point, applied = dust_start(LaplaceRefiner(model), 0, seed=4)
    assert 3. < point["hot_lam"] < 4.
    assert applied == {"log_hot_width": pytest.approx(np.log(.4))}


def test_retry_rejects_lower_uncertified_score(monkeypatch):
    fit = make_fit(monkeypatch, 6., .1)
    scores = iter([4., 3., 5., 7., 1., 2.])

    def refine(self, point):
        score = next(scores)
        return point, score, dict(certified=score != 1.), score

    monkeypatch.setattr(LaplaceRefiner, "refine", refine)
    refiner = LaplaceRefiner(fit._model)
    fit._fit_map(2, .01, False, True, 1, False, refiner)
    assert fit.map_result["best_start"] == 5
    assert refiner.winning_curvature == 2.
    assert not fit.map_result["staged"]
    assert not fit.map_result["adam_params"]


def test_late_certification_and_failed_retry(monkeypatch):
    fit = make_fit(monkeypatch, 6., .1)
    calls = iter(range(10))

    def refine(self, point):
        index = next(calls)
        if index == 8:
            raise FloatingPointError("Invalid unconstrained seed")
        return point, float(index), dict(certified=index >= 7), index

    monkeypatch.setattr(LaplaceRefiner, "refine", refine)
    refiner = LaplaceRefiner(fit._model)
    fit._fit_map(2, .01, False, False, None, False, refiner)
    starts = fit.map_result["starts"]
    assert len(starts) == 10
    assert starts[8]["error"] == "Invalid unconstrained seed"
    assert not starts[8]["certified"]
    assert starts[9]["parent_start"] == fit.map_result["best_start"] == 7
    assert refiner.winning_curvature == 7


@pytest.mark.parametrize("method", ["optax", "optax+nuts", "svi"])
def test_certified_mode_for_map_and_warm_starts(monkeypatch, method):
    fit = make_fit(monkeypatch, 1., .1)
    fit.config.inference.method = method
    fit.config.inference.map_steps = 2
    fit.config.inference.staged_map = False
    fit.config.inference.svi_steps = 2
    fit.config.inference.num_samples = 4
    scores = iter([1., 3., 2., 4.])

    def refine(self, point):
        score = next(scores)
        return point, score, dict(certified=score != 1.), score

    def nuts(**kwargs):
        assert kwargs["use_map_init"]
        assert "adam_params" not in fit.map_result
        assert np.exp(fit.map_result["median"]["log_hot_lam"]) == pytest.approx(2.)

    monkeypatch.setattr(LaplaceRefiner, "refine", refine)
    monkeypatch.setattr(fit, "fit_nuts", nuts)
    result = fit.fit(progress_bar=False)
    assert result.method == method
    assert fit.map_result["best_start"] == 2
    assert fit.map_result["starts"][2]["method"] == "direct_lbfgs"
    np.testing.assert_equal(fit.map_result["losses"], [2.])
    if method != "optax+nuts":
        assert fit.map_result["adam_losses"].size == 0
    if method == "svi":
        assert np.isfinite(fit.approx_result["losses"]).all()


def test_photometry_starts_use_observed_psf_and_preserve_support():
    def components():
        amp = numpyro.sample("log_agn_amp", dist.Normal(0., 2.))
        bc = numpyro.sample("spectral_balmer_norm", dist.LogNormal(0., 1.))
        numpyro.sample("ebv_agn", dist.Uniform(.1, .3))
        numpyro.sample("log_spectrum_scale", dist.Normal(0., 1.).expand([2]).to_event(1))
        numpyro.deterministic("disk_fluxes", jnp.exp(amp) * jnp.ones(9))
        numpyro.deterministic("spectral_balmer_photometry", bc * jnp.ones(9))

    ctx = SimpleNamespace(
        fluxes=np.array([2., 4., 8., 100., 100., 100., 100., -1., np.nan]),
        filter_effective_wavelength_jax=np.array([5000.] * 6 + [20000., 5000., 5000.]),
        data_mask=np.arange(9) != 4, upper_limits=np.arange(9) == 5, spec_mask=[True],
    )
    methods = ["psf"] * 9
    methods[3] = "aperture"
    initial = dict(log_agn_amp=jnp.log(3.), spectral_balmer_norm=jnp.array(1.),
                   ebv_agn=jnp.array(.2), log_spectrum_scale=jnp.ones(2))
    refiner = LaplaceRefiner(components)
    points = list(photometry_starts(refiner, ctx, methods, components, dict.fromkeys(range(4), initial)))
    assert len(points) == 4
    for i, point, overrides in points:
        assert np.exp(point["log_agn_amp"]) == pytest.approx(4. * (.55, .70, .85, .95)[i])
        assert point["spectral_balmer_norm"] == pytest.approx(.32)
        assert "ebv_agn" not in overrides
        assert point["ebv_agn"] == pytest.approx(.2)
        np.testing.assert_array_equal(point["log_spectrum_scale"], np.zeros(2))
    assert np.exp(initial["log_agn_amp"]) == pytest.approx(3.)
    np.testing.assert_array_equal(initial["log_spectrum_scale"], np.ones(2))
    for metadata in (None, ["model"] * 9):
        assert not list(photometry_starts(refiner, ctx, metadata, components, {0: initial}))
    ctx.spec_mask = [False]
    assert not list(photometry_starts(refiner, ctx, methods, components, {0: initial}))
    ctx.spec_mask = [True]
    ctx.data_mask[:] = False
    assert not list(photometry_starts(refiner, ctx, methods, components, {0: initial}))


@pytest.mark.parametrize("chi,first,best,count", [(1., 4., 0, 4), (6., 4., 8, 10), (6., 2., 0, 10)])
def test_photometry_retries_retain_original_candidates(monkeypatch, tmp_path, chi, first, best, count):
    fit = make_fit(monkeypatch, chi, .1)
    fit.config.photometry.photometry_method = ["psf"]
    fit.context = SimpleNamespace(
        fluxes=np.array([5.]), filter_effective_wavelength_jax=np.array([6000.]),
        spec_mask=[True], data_mask=np.array([True]), upper_limits=np.array([False]), mw_ebv=0.,
    )
    original = core.grahsp_photometric_model

    def model(context, **kwargs):
        original(context, **kwargs)
        if kwargs.get("include_components"):
            numpyro.deterministic("disk_fluxes", jnp.ones(1))
    monkeypatch.setattr(core, "grahsp_photometric_model", model)
    scores = iter([first, 5., 7., 8., 6., 6., 5., 1., 3., 5.])

    def refine(self, point):
        score = next(scores)
        return point, score, dict(certified=score != 1.), score

    monkeypatch.setattr(LaplaceRefiner, "refine", refine)
    refiner = LaplaceRefiner(fit._model)
    fit._fit_map(2, .01, False, False, None, False, refiner)
    records = fit.map_result["starts"]
    assert len(records) == count
    assert fit.map_result["best_start"] == best
    assert refiner.winning_curvature == records[best]["loss"]
    if count > 4:
        assert [r["method"] for r in records[4:]] == ["dust_retry"] * 2 + ["photometry_retry"] * 4
        assert [r["parent_start"] for r in records[6:]] == list(range(4))
        assert not records[7]["certified"]
        if best == 8:
            assert not fit.map_result["adam_params"]
        with h5py.File(fit.save(tmp_path), "r") as handle:
            assert fit._read_hdf5_node(handle, "map_starts")["starts"] == records
