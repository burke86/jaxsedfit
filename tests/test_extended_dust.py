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


def test_type1_log_reddening_density_sampling_and_inference_transform():
    from scipy.stats import t

    from jaxsedfit.fitting.approximate import site_transforms
    from jaxsedfit.model.dustlaw import LogHalfStudentT4

    prior = LogHalfStudentT4(0.03)
    reference = t(df=4, scale=0.03)
    mass = reference.cdf(3.0) - 0.5
    log_e = np.log(np.geomspace(1e-9, 2.99, 101))
    expected = reference.logpdf(np.exp(log_e)) + log_e - np.log(mass)
    np.testing.assert_allclose(prior.log_prob(log_e), expected, atol=5e-6)
    assert np.isneginf(prior.log_prob(np.log(3.0)))

    key = jax.random.PRNGKey(1)
    draws = np.asarray(prior.sample(key, (1024,)))
    assert np.all(np.isfinite(draws) & (draws < np.log(3.0)))
    quantiles = (reference.cdf(np.exp(draws)) - 0.5) / mass
    np.testing.assert_allclose(quantiles, jax.random.uniform(key, draws.shape), atol=5e-7)

    transform = site_transforms({"log_ebv_agn": {"fn": prior}})["log_ebv_agn"]

    def density(x):
        y = transform(x)
        return prior.log_prob(y) + transform.log_abs_det_jacobian(x, y)

    for value in np.log([1e-7, 0.03, 2.99]):
        x = transform.inv(value)
        np.testing.assert_allclose(transform(x), value, atol=3e-6)
        assert np.isfinite(jax.grad(density)(x))
        assert np.isfinite(jax.hessian(density)(x))
