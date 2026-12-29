"""SplitNormal prior: density, gradient, draws and storage in saved fits."""

import jax
import numpy as np
import numpyro.distributions as dist
import pytest

from jaxsedfit.config import AGNPriorConfig, PriorConfig, serialize_config, _mapping_to_numpyro_distribution
from jaxsedfit.model.priors import _prior_distribution
from jaxsedfit.spectral.reparameterization import SplitNormal

jax.config.update("jax_enable_x64", True)
PRIOR = (-2.33, 0.15, 0.30)


def test_density_is_normalized_and_smooth():
    prior = SplitNormal(*PRIOR)
    x = np.linspace(-5.0, 1.0, 200001)
    assert np.trapezoid(np.exp(np.asarray(prior.log_prob(x))), x) == pytest.approx(1.0, abs=1e-8)
    for side, width in ((-1.0, 0.15), (1.0, 0.30)):
        drop = prior.log_prob(-2.33) - prior.log_prob(-2.33 + 2.0 * side * width)
        assert float(drop) == pytest.approx(2.0)
    slope = jax.vmap(jax.grad(prior.log_prob))(np.array([-2.33 - 1e-9, -2.33, -2.33 + 1e-9, -4.0]))
    assert np.all(np.isfinite(slope)) and np.all(np.abs(slope[:3]) < 1e-6)


def test_equal_widths_are_a_normal():
    x = np.linspace(-4.0, 0.0, 9)
    np.testing.assert_allclose(SplitNormal(-2.33, 0.3, 0.3).log_prob(x), dist.Normal(-2.33, 0.3).log_prob(x))


def test_draws_follow_the_density():
    draws = np.asarray(SplitNormal(*PRIOR).sample(jax.random.PRNGKey(0), (200000,)))
    assert np.mean(draws < -2.33) == pytest.approx(1.0 / 3.0, abs=0.005)
    assert np.mean(draws) == pytest.approx(-2.33 + np.sqrt(2.0 / np.pi) * 0.15, abs=0.003)


def test_saved_mapping_restores_the_same_prior():
    saved = serialize_config(PriorConfig(agn=AGNPriorConfig(pl_slope=SplitNormal(*PRIOR))))["agn"]["pl_slope"]
    assert saved == {"dist": "SplitNormal", "loc": -2.33, "scale_low": 0.15, "scale_high": 0.30}
    for prior in (_mapping_to_numpyro_distribution(saved), _prior_distribution({"pl_slope": saved}, "pl_slope", dist.Normal())):
        assert isinstance(prior, SplitNormal)
        assert [float(prior.loc), float(prior.scale_low), float(prior.scale_high)] == list(PRIOR)
