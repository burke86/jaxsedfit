"""TruncatedSplitNormal prior: density, gradient, draws and storage in saved fits."""

import jax
import numpy as np
import numpyro.distributions as dist
import pytest

from jaxsedfit.config import AGNPriorConfig, PriorConfig, serialize_config, _mapping_to_numpyro_distribution
from jaxsedfit.model.priors import _prior_distribution
from jaxsedfit.spectral.reparameterization import TruncatedSplitNormal

jax.config.update("jax_enable_x64", True)
PRIOR = (-2.33, 0.15, 0.30)


def test_density_is_normalized_and_smooth():
    prior = TruncatedSplitNormal(*PRIOR, low=-6.0, high=2.0)
    x = np.linspace(-5.0, 1.0, 200001)
    assert np.trapezoid(np.exp(np.asarray(prior.log_prob(x))), x) == pytest.approx(1.0, abs=1e-8)
    for side, width in ((-1.0, 0.15), (1.0, 0.30)):
        drop = prior.log_prob(-2.33) - prior.log_prob(-2.33 + 2.0 * side * width)
        assert float(drop) == pytest.approx(2.0)
    slope = jax.vmap(jax.grad(prior.log_prob))(np.array([-2.33 - 1e-9, -2.33, -2.33 + 1e-9, -4.0]))
    assert np.all(np.isfinite(slope)) and np.all(np.abs(slope[:3]) < 1e-6)


def test_equal_widths_are_a_normal():
    x = np.linspace(-4.0, 0.0, 9)
    np.testing.assert_allclose(TruncatedSplitNormal(-2.33, 0.3, 0.3, low=-6.0, high=2.0).log_prob(x), dist.Normal(-2.33, 0.3).log_prob(x))


def test_draws_follow_the_density():
    draws = np.asarray(TruncatedSplitNormal(*PRIOR, low=-6.0, high=2.0).sample(jax.random.PRNGKey(0), (200000,)))
    assert np.mean(draws < -2.33) == pytest.approx(1.0 / 3.0, abs=0.005)
    assert np.mean(draws) == pytest.approx(-2.33 + np.sqrt(2.0 / np.pi) * 0.15, abs=0.003)


def test_saved_mapping_restores_the_same_prior():
    saved = serialize_config(PriorConfig(agn=AGNPriorConfig(pl_slope=TruncatedSplitNormal(*PRIOR, low=-6.0, high=2.0))))["agn"]["pl_slope"]
    assert saved == {"dist": "TruncatedSplitNormal", "low": -6.0, "high": 2.0, "loc": -2.33, "scale_low": 0.15, "scale_high": 0.30}
    for prior in (_mapping_to_numpyro_distribution(saved), _prior_distribution({"pl_slope": saved}, "pl_slope", dist.Normal())):
        assert isinstance(prior, TruncatedSplitNormal)
        assert [float(prior.loc), float(prior.scale_low), float(prior.scale_high)] == list(PRIOR)


def test_bounded_density_transform_and_draws():
    from numpyro.distributions.transforms import biject_to
    from scipy.special import ndtr

    low, loc, high = np.log([1.4, 2.0, 5.5])
    prior = TruncatedSplitNormal(loc, 0.15, 0.35, low=low, high=high)
    x = np.linspace(low, high, 200001)
    assert np.trapezoid(np.exp(np.asarray(prior.log_prob(x))), x) == pytest.approx(1.0, abs=1e-10)
    assert np.all(np.isneginf(prior.log_prob(np.array([low - 1e-6, high + 1e-6]))))
    assert jax.grad(prior.log_prob)(loc) == 0.0
    transform = biject_to(prior.support)

    def density(u):
        return prior.log_prob(transform(u)) + transform.log_abs_det_jacobian(u, transform(u))

    for u in (-2.0, 0.3, 1.5):
        fd = (density(u + 1e-5) - density(u - 1e-5)) / 2e-5
        assert jax.grad(density)(u) == pytest.approx(float(fd), abs=1e-7)

    draws = np.asarray(prior.sample(jax.random.PRNGKey(7), (200000,)))
    assert low <= draws.min() < draws.max() <= high
    left = 0.15 * (0.5 - ndtr((low - loc) / 0.15))
    right = 0.35 * (ndtr((high - loc) / 0.35) - 0.5)
    for point in (loc - 0.15, loc, loc + 0.35):
        scale = 0.15 if point < loc else 0.35
        expected = (left + scale * (ndtr((point - loc) / scale) - 0.5)) / (left + right)
        assert np.mean(draws < point) == pytest.approx(expected, abs=0.005)

    saved = serialize_config(PriorConfig(agn=AGNPriorConfig(log_hot_lam=prior)))["agn"]["log_hot_lam"]
    for restored in (_mapping_to_numpyro_distribution(saved),
                     _prior_distribution({"log_hot_lam": saved}, "log_hot_lam", dist.Normal())):
        assert isinstance(restored, TruncatedSplitNormal)
        np.testing.assert_allclose(restored.log_prob(x), prior.log_prob(x))


@pytest.mark.parametrize("low, high", [(0.0, 0.0), (0.1, 1.0), (-1.0, -0.1)])
def test_truncated_split_normal_requires_interval_containing_mode(low, high):
    with pytest.raises(ValueError, match="low <= loc <= high"):
        TruncatedSplitNormal(0.0, 0.15, 0.35, low=low, high=high)
