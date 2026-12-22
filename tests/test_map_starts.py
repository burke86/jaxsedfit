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
