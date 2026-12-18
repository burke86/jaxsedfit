import jax
import numpy as np

from jaxsedfit.config import GalaxyConfig
from jaxsedfit.model.dustlaw import ExtendedLogEBV


def test_extended_dust():
    assert not GalaxyConfig().extend_dust
    prior = ExtendedLogEBV()
    x = np.linspace(-40, np.log(10), 100001)
    mass = np.exp(prior.log_prob((x[:-1] + x[1:]) / 2)).sum() * np.diff(x)[0]
    np.testing.assert_allclose(mass, 1, atol=1e-5)
    assert np.isneginf(prior.log_prob(3.0))
    draws = np.asarray(prior.sample(jax.random.PRNGKey(42), (50000,)))
    assert np.isfinite(draws).all() and draws.max() < np.log(10)
    assert abs((draws < np.log(.01)).mean() - 1 / (1 + np.log(1000))) < .008
