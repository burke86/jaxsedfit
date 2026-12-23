"""Regression checks for single-object MAP restart selection."""

from types import SimpleNamespace

import h5py
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest

from jaxsedfit import JAXSEDFit
from jaxsedfit.config import InferenceConfig, OutputConfig
from jaxsedfit.fitting import core
from test_io import _minimal_config


def test_four_distinct_optimizations_match_final_density(monkeypatch, tmp_path):
    def toy(context, **kwargs):
        x = numpyro.sample("x", dist.Normal(0., 1.))
        numpyro.sample("y", dist.Normal(x, 1.), obs=0.5)

    monkeypatch.setattr(core, "grahsp_photometric_model", toy)
    monkeypatch.setattr(core, "build_model_context", lambda cfg: SimpleNamespace(mw_ebv=0.))
    cfg = _minimal_config()
    cfg.inference.seed = 3
    fit = JAXSEDFit(cfg)
    result = fit.fit_map(steps=3, staged=False, progress_bar=False)
    starts = fit.map_result["starts"]
    assert [s["full_seed"] for s in starts] == [3, 13, 23, 33]
    assert len({s["loss"] for s in starts}) == 4
    assert all(s["steps"] == 3 and s["tail_finite"] for s in starts)
    scores = [s["loss"] for s in starts]
    assert fit.map_result["best_start"] == np.argmin(scores)
    x = float(result.median["x"])
    assert min(scores) == pytest.approx(np.log(2 * np.pi) + (x**2 + (x - 0.5)**2) / 2)
    assert cfg.inference.seed == 3
    fit._compact_map_warm_start()
    assert fit.map_result["starts"] == starts
    with h5py.File(fit.save(tmp_path), "r") as handle:
        record = fit._read_hdf5_node(handle, "map_starts")
    assert record["best_start"] == np.argmin(scores)
    assert record["starts"] == starts


@pytest.mark.parametrize("all_bad", [False, True])
def test_invalid_start_cannot_win(monkeypatch, all_bad):
    fit = JAXSEDFit.__new__(JAXSEDFit)
    fit.config = SimpleNamespace(inference=InferenceConfig(seed=3), output=OutputConfig())
    candidates = iter([(np.nan, -10.), (0., np.inf), (1., 2.), (2., 3.)])

    def stage(*args, **kwargs):
        x, score = next(candidates)
        result = SimpleNamespace(params={}, losses=np.ones(3))
        return result, {"x": np.asarray(x)}, np.nan if all_bad else score

    monkeypatch.setattr(fit, "_run_map_svi", stage)
    if all_bad:
        with pytest.raises(RuntimeError, match="No finite MAP"):
            fit.fit_map(staged=False, steps=3)
        assert fit.map_result is None
    else:
        fit.fit_map(staged=False, steps=3)
        assert fit.map_result["best_start"] == 2
        assert [s["finite"] for s in fit.map_result["starts"]] == [False, False, True, True]


def test_refined_laplace_recovers_gaussian_after_one_adam_step(monkeypatch, tmp_path):
    def model(context, **kwargs):
        x = numpyro.sample("x", dist.Normal(0., 1.))
        numpyro.sample("y", dist.Normal(x, 1.), obs=4.)

    monkeypatch.setattr(core, "grahsp_photometric_model", model)
    monkeypatch.setattr(core, "build_model_context", lambda cfg: SimpleNamespace(mw_ebv=0.))
    fit = JAXSEDFit(_minimal_config())
    fit.fit_laplace(steps=1, staged=False, num_samples=4000, progress_bar=False)
    records = fit.map_result["starts"]
    assert len(records) == 4
    assert all(s["certified"] and s["iterations"] > 0 for s in records)
    assert all(s["loss"] < s["initial_potential"] for s in records)
    assert fit.approx_result["hessian_min_eigenvalue"] == pytest.approx(2.)
    assert np.median(fit.samples["x"]) == pytest.approx(2., abs=1e-5)
    assert np.var(fit.samples["x"]) == pytest.approx(.5, abs=.06)
    with h5py.File(fit.save(tmp_path), "r") as handle:
        assert "linearized_laplace" in handle and "map_starts" in handle


@pytest.mark.parametrize("certified_at,expected", [(1, 4), (5, 6), (None, 8)])
def test_laplace_adds_starts_only_until_one_is_certified(monkeypatch, certified_at, expected):
    monkeypatch.setattr(core, "build_model_context", lambda cfg: SimpleNamespace(mw_ebv=0.))
    fit = JAXSEDFit(_minimal_config())
    seeds = []

    def stage(model, **kwargs):
        seeds.append(kwargs["rng_seed"])
        return SimpleNamespace(losses=np.ones(3), params={}), {"x": np.array(0.)}, 1.

    class Refiner:
        def refine(self, point):
            index = len(seeds) - 1
            return point, float(index), {"certified": index == certified_at}, ("x", index)

    monkeypatch.setattr(fit, "_run_map_svi", stage)
    refiner = Refiner()
    if certified_at is None:
        with pytest.raises(RuntimeError, match="No certified Laplace mode in 8 starts"):
            fit._fit_map(3, .01, False, False, None, None, refiner)
    else:
        fit._fit_map(3, .01, False, False, None, None, refiner)
        assert fit.map_result["best_start"] == certified_at
        assert refiner.winning_curvature == ("x", certified_at)
    assert len(seeds) == len(set(seeds)) == expected
