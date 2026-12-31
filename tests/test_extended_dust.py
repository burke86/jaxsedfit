import jax
import numpy as np

from jaxsedfit.model.dustlaw import ExtendedLogEBV


def test_extended_dust():
    prior = ExtendedLogEBV()
    x = np.linspace(-40, np.log(10), 100001)
    mass = np.exp(prior.log_prob((x[:-1] + x[1:]) / 2)).sum() * np.diff(x)[0]
    np.testing.assert_allclose(mass, 1, atol=1e-5)
    assert np.isneginf(prior.log_prob(3.0))
    draws = np.asarray(prior.sample(jax.random.PRNGKey(42), (50000,)))
    assert np.isfinite(draws).all() and draws.max() < np.log(10)
    assert abs((draws < np.log(.01)).mean() - 1 / (1 + np.log(1000))) < .008


def test_quantile_cancels_prior_cusp_and_preserves_density():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jaxsedfit.model.dustlaw import ExtendedLogEBV
    prior = ExtendedLogEBV()
    tr = prior.laplace_transform()

    def density(x):
        y = tr(x)
        return prior.log_prob(y) + tr.log_abs_det_jacobian(x, y)

    for x in jnp.linspace(-4., 3., 15):
        np.testing.assert_allclose(tr.inv(tr(x)), x, atol=3e-5)
        np.testing.assert_allclose(density(x), -.5*(x*x+np.log(2*np.pi)), atol=1e-5)
        np.testing.assert_allclose(jax.grad(density)(x), -x, atol=1e-5)
        np.testing.assert_allclose(jax.hessian(density)(x), -1., atol=1e-5)
