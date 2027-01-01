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
        numpyro.sample("s_mean", dist.TruncatedNormal(0.05, 0.02, low=0.0))
        numpyro.deterministic("quadratic", jnp.square(x))

    monkeypatch.setattr(core, "grahsp_photometric_model", toy)
    fit = JAXSEDFit(cfg)
    widths = np.array([0.03, 0.04, 0.06, 0.07])
    fit.samples = {"x": np.array([1., 1.5, 2.5, 3.]), "s_mean": widths}
    fit._ensure_fit_state().approx_result = {"method": "laplace", "hessian_min_eigenvalue": 1.}
    filename = fit.save(tmp_path / "toy_samples.h5")
    for obj in (fit, JAXSEDFit.load(filename)):
        np.testing.assert_allclose(obj.samples["s_mean"], widths)
        result = obj.predict(required_return_sites=["quadratic", "s_mean"])
        np.testing.assert_allclose(result["quadratic"], [0., 2., 6., 8.])
        np.testing.assert_allclose(result["s_mean"], widths)
