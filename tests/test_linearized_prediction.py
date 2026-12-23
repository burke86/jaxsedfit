"""End-to-end linearization of nonlinear deterministic sites."""
import numpy as np
import numpyro
import numpyro.distributions as dist
import jax.numpy as jnp
from jaxsedfit import JAXSEDFit
from jaxsedfit.fitting import core
from test_batched import _chimera_configs


def test_linearized_prediction_survives_save(tmp_path, monkeypatch):
    cfg = _chimera_configs(tmp_path, monkeypatch, n=1)[0]

    def toy(context, **kwargs):
        x = numpyro.sample("x", dist.Normal(0, 1))
        numpyro.deterministic("quadratic", jnp.square(x))

    monkeypatch.setattr(core, "grahsp_photometric_model", toy)
    fit = JAXSEDFit(cfg)
    fit.samples = {"x": np.array([1., 1.5, 2.5, 3.])}
    fit._ensure_fit_state().approx_result = {"method": "laplace", "hessian_min_eigenvalue": 1.}
    filename = fit.save(tmp_path / "toy_samples.h5")
    for obj in (fit, JAXSEDFit.load(filename)):
        result = obj.predict(required_return_sites=["quadratic"])
        np.testing.assert_allclose(result["quadratic"], [0., 2., 6., 8.])
